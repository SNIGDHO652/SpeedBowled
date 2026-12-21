// NCHW, float32, stride 2, 3x3 convolution with one-pixel zero padding.
// The CPU also verifies this specialized path against the loaded ONNX graph.
function conv(channels, n) {
  const edge = n / 2;
  return `
 @compute @workgroup_size(64)
 fn main(@builtin(global_invocation_id) g:vec3u) {
  let k=g.x;let oc=k/${edge * edge}u;
  let x=i32(k%${edge}u)*2-1;let y=i32((k/${edge}u)%${edge}u)*2-1;
  var sum=bias[oc];
  for(var c=0;c<${channels};c++){
   for(var j=0;j<3;j++){
    for(var i=0;i<3;i++){
     if(x+i>=0 && y+j>=0 && x+i<${n} && y+j<${n}){
      sum+=pixels[c*${n * n}+(y+j)*${n}+x+i]*weights[(i32(oc)*${channels}+c)*9+j*3+i];
     }
    }
   }
  }
  dst[k]=max(0.,sum);
 }`;
}
const dense = `
 @compute @workgroup_size(64)
 fn main(@builtin(global_invocation_id) g:vec3u){
  let k=g.x;
  var sum=bias[k];
  for(var i=0u;i<2048u;i++){sum+=pixels[i]*weights[k*2048u+i];}
  dst[k]=max(0.,sum);
 }`;
export async function accelerator(w) {
  if (!navigator.gpu) throw Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw Error('No GPU adapter');
  const d = await adapter.requestDevice();
  let fault = false;
  d.lost.then(() => (fault = true));
  d.addEventListener('uncapturederror', () => (fault = true));
  const buffer = (size, data) => {
    const b = d.createBuffer({
      size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    if (data) d.queue.writeBuffer(b, 0, data);
    return b;
  };
  try {
    const layers = [],
      input = buffer(3 * 64 * 64 * 4);
    let from = input;
    for (const [idx, length, shader] of [
      [0, 16384, conv(3, 64)],
      [2, 8192, conv(16, 32)],
      [4, 2048, conv(32, 16)],
      [7, 64, dense],
    ]) {
      const code =
        `
    @group(0) @binding(0) var<storage,read> pixels:array<f32>;
    @group(0) @binding(1) var<storage,read> weights:array<f32>;
    @group(0) @binding(2) var<storage,read> bias:array<f32>;
    @group(0) @binding(3) var<storage,read_write> dst:array<f32>;
   ` + shader;
      const pipe = await d.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: d.createShaderModule({ code }), entryPoint: 'main' },
      });
      const weights = w[idx + '.weight'].data,
        bias = w[idx + '.bias'].data,
        out = buffer(length * 4);
      const bufs = [from, buffer(weights.byteLength, weights), buffer(bias.byteLength, bias), out];
      const group = d.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      layers.push({ pipe, group, length });
      from = out;
    }
    const read = d.createBuffer({
      size: 256,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    return {
      close: () => d.destroy(),
      async features(pixels) {
        if (fault) throw Error('WebGPU interrupted');
        d.queue.writeBuffer(input, 0, pixels);
        const cmd = d.createCommandEncoder();
        for (const l of layers) {
          const pass = cmd.beginComputePass();
          pass.setPipeline(l.pipe);
          pass.setBindGroup(0, l.group);
          pass.dispatchWorkgroups(l.length / 64);
          pass.end();
        }
        cmd.copyBufferToBuffer(from, 0, read, 0, 256);
        d.queue.submit([cmd.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        try {
          const x = Array.from(new Float32Array(read.getMappedRange()));
          if (fault || !x.every(Number.isFinite)) throw Error('GPU inference error');
          return x;
        } finally {
          read.unmap();
        }
      },
    };
  } catch (e) {
    d.destroy();
    throw e;
  }
}
