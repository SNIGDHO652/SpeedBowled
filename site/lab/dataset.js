const table = Uint32Array.from({ length: 256 }, (_, x) => {
  for (let j = 0; j < 8; j++) x = x & 1 ? 0xedb88320 ^ (x >>> 1) : x >>> 1;
  return x >>> 0;
});
function crc(bytes) {
  let n = 0xffffffff;
  for (const b of bytes) n = table[(n ^ b) & 255] ^ (n >>> 8);
  return (n ^ 0xffffffff) >>> 0;
}
export function zip(records) {
  if (records.length >= 65534) throw Error('Split this job into smaller datasets.');
  const entries = [],
    directory = [],
    encoder = new TextEncoder();
  let offset = 0,
    dirSize = 0;
  const u16 = (n) => [n & 255, (n >>> 8) & 255],
    u32 = (n) => [...u16(n), ...u16(n >>> 16)];
  function file(path, bytes) {
    const name = encoder.encode(path),
      size = bytes.length;
    if (offset + size > 1024 * 1024 * 1024)
      throw Error('Please export smaller datasets below 1 GiB.');
    const common = [
      ...u16(20),
      ...u16(0),
      ...u16(0),
      ...u16(0),
      ...u16(33),
      ...u32(crc(bytes)),
      ...u32(size),
      ...u32(size),
      ...u16(name.length),
      ...u16(0),
    ];
    const local = new Uint8Array([...u32(0x04034b50), ...common, ...name]);
    const central = new Uint8Array([
      ...u32(0x02014b50),
      ...u16(20),
      ...common,
      ...u16(0),
      ...u16(0),
      ...u16(0),
      ...u32(0),
      ...u32(offset),
      ...name,
    ]);
    entries.push(local, bytes);
    directory.push(central);
    offset += local.length + size;
    dirSize += central.length;
  }
  const lines = ['image,dx,dy,radius,split'];
  records.forEach((a, i) => {
    const name = 'crops/ball_' + String(i + 1).padStart(6, '0') + '.png';
    file(
      name,
      Uint8Array.from(atob(a.png), (c) => c.charCodeAt(0)),
    );
    lines.push([name, a.dx.toFixed(9), a.dy.toFixed(9), a.radius.toFixed(9), a.split].join(','));
  });
  file('labels.csv', encoder.encode(lines.join('\r\n') + '\r\n'));
  const count = directory.length;
  const end = new Uint8Array([
    ...u32(0x06054b50),
    ...u16(0),
    ...u16(0),
    ...u16(count),
    ...u16(count),
    ...u32(dirSize),
    ...u32(offset),
    ...u16(0),
  ]);
  return new Blob([...entries, ...directory, end], { type: 'application/zip' });
}
