// Two masks per pass, four pixels per invocation to pack readback into bytes.
// Keep temporal association and contour solving sequential on the worker.
const shader = `
struct Rule { hsv: vec4f, tolerance: vec4f };
@group(0) @binding(0) var current: texture_2d<f32>;
@group(0) @binding(1) var previous: texture_2d<f32>;
@group(0) @binding(2) var<uniform> rule: Rule;
@group(0) @binding(3) var<storage,read_write> masks: array<u32>;

fn hsv(rgb:vec3f) -> vec3f {
  let peak=max(rgb.r,max(rgb.g,rgb.b));
  let delta=peak-min(rgb.r,min(rgb.g,rgb.b));
  var h=0.0;
  if(delta>0.0){
    if(peak==rgb.r){h=(rgb.g-rgb.b)/delta;}
    else if(peak==rgb.g){h=(rgb.b-rgb.r)/delta+2.0;}
    else{h=(rgb.r-rgb.g)/delta+4.0;}
  }
  let hue=round(30.0*h+180.0);
  return vec3f(hue-180.0*floor(hue/180.0),round(255.0*delta/max(peak,0.000001)),round(255.0*peak));
}

@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let dims=textureDimensions(current);
  let stride=(dims.x+3u)/4u;
  if(id.x>=stride||id.y>=dims.y){return;}
  var color=0u;
  var moving=0u;
  for(var lane=0u;lane<4u;lane++){
    let px=vec2u(4u*id.x+lane,id.y);
    if(px.x>=dims.x){break;}
    let rgb=textureLoad(current,px,0).rgb;
    let other=textureLoad(previous,px,0).rgb;
    let diff=abs(hsv(rgb)-rule.hsv.xyz);
    let mask=255u<<(lane*8u);
    if(min(diff.x,180.0-diff.x)<=rule.tolerance.x && all(diff.yz<=rule.tolerance.yz)){
      color=color|mask;
    }
    let luma=vec3f(0.299,0.587,0.114);
    if(abs(round(dot(rgb,luma)*255.0)-round(dot(other,luma)*255.0))>9.0){moving=moving|mask;}
  }
  let i=id.y*stride+id.x;
  masks[i]=color;
  masks[i+stride*dims.y]=moving;
}`;

export async function gpuMasks(width, height, hsv, tolerance) {
  if (!navigator.gpu) throw Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  try {
    let lost = false,
      flip = 0,
      fault = null;
    device.lost.then(() => {
      lost = true;
    });
    device.addEventListener('uncapturederror', (e) => {
      fault = e.error;
    });
    const stride = Math.ceil(width / 4) * 4,
      plane = stride * height,
      bytes = 2 * plane;
    if (
      bytes > device.limits.maxStorageBufferBindingSize ||
      Math.max(width, height) > device.limits.maxTextureDimension2D
    )
      throw Error('Clip exceeds device limits');
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: shader }),
        entryPoint: 'main',
      },
    });
    const textures = [0, 1].map(() =>
      device.createTexture({
        size: [width, height],
        format: 'rgba8unorm',
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          GPUTextureUsage.RENDER_ATTACHMENT,
      }),
    );
    const rule = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(rule, 0, new Float32Array([...hsv, 0, ...tolerance, 0]));
    const result = device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const staging = device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const groups = [0, 1].map((i) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: textures[i].createView() },
          { binding: 1, resource: textures[1 - i].createView() },
          { binding: 2, resource: { buffer: rule } },
          { binding: 3, resource: { buffer: result } },
        ],
      }),
    );
    return {
      close() {
        device.destroy();
      },
      async classify(canvas, color, motion) {
        if (lost || fault) throw fault || Error('WebGPU lost');
        device.pushErrorScope('validation');
        device.queue.copyExternalImageToTexture({ source: canvas }, { texture: textures[flip] }, [
          width,
          height,
        ]);
        const cmd = device.createCommandEncoder(),
          pass = cmd.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, groups[flip]);
        pass.dispatchWorkgroups(Math.ceil(width / 32), Math.ceil(height / 8));
        pass.end();
        cmd.copyBufferToBuffer(result, 0, staging, 0, bytes);
        device.queue.submit([cmd.finish()]);
        const [error] = await Promise.all([
          device.popErrorScope(),
          staging.mapAsync(GPUMapMode.READ),
        ]);
        if (lost || error || fault) throw error || fault || Error('WebGPU lost');
        try {
          const data = new Uint8Array(staging.getMappedRange());
          function unpack(dst, offset) {
            if (stride === width) dst.set(data.subarray(offset, offset + plane));
            else
              for (let y = 0; y < height; y++)
                dst.set(data.subarray(offset + y * stride, offset + y * stride + width), y * width);
          }
          unpack(color, 0);
          unpack(motion, plane);
        } finally {
          staging.unmap();
        }
        flip = 1 - flip;
      },
    };
  } catch (e) {
    device.destroy();
    throw e;
  }
}
