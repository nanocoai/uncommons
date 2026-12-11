// Minimal FLAC decoder in plain TypeScript (no ffmpeg/wasm). Decodes 16-bit (or <=24-bit) FLAC to
// Int16 (<=16-bit) or Int32 samples per channel. Correctness check: STREAMINFO carries the MD5 of the decoded audio,
// and `bun flac.ts FILE...` decodes each file and compares against it.

export type Flac = { rate: number; channels: number; bits: number; samples: number; md5: string; data: (Int16Array | Int32Array)[] };

class Bits {
  p = 0; // bit position
  constructor(readonly b: Uint8Array) {}
  u(n: number): number {
    if (this.p + n > this.b.length * 8) throw new Error("truncated FLAC frame");
    let v = 0;
    while (n > 0) {
      const off = this.p & 7, take = Math.min(8 - off, n);
      v = v * (1 << take) + ((this.b[this.p >>> 3] >>> (8 - off - take)) & ((1 << take) - 1));
      this.p += take; n -= take;
    }
    return v;
  }
  s(n: number): number { const v = this.u(n); return n && v >= 2 ** (n - 1) ? v - 2 ** n : v; }
  unary(): number { // count zeros up to the next 1, consuming the 1
    let z = 0;
    while (this.p < this.b.length * 8) {
      const off = this.p & 7, byte = (this.b[this.p >>> 3] << off) & 0xff;
      if (byte) { const lz = Math.clz32(byte) - 24; this.p += lz + 1; return z + lz; }
      z += 8 - off; this.p += 8 - off;
    }
    throw new Error("truncated FLAC unary code");
  }
  align() { this.p = (this.p + 7) & ~7; }
}

function residual(r: Bits, out: Int32Array, n: number, order: number) {
  const method = r.u(2);
  if (method > 1) throw new Error("reserved residual coding method");
  const pbits = method ? 5 : 4, esc = method ? 31 : 15, porder = r.u(4);
  let i = order;
  for (let part = 0; part < 1 << porder; part++) {
    const cnt = (n >> porder) - (part ? 0 : order), k = r.u(pbits);
    if (k === esc) { const nb = r.u(5); for (let j = 0; j < cnt; j++) out[i++] = r.s(nb); continue; }
    for (let j = 0; j < cnt; j++) {
      const v = r.unary() * 2 ** k + r.u(k);
      out[i++] = v % 2 ? -(v + 1) / 2 : v / 2;
    }
  }
}

function subframe(r: Bits, n: number, bps: number): Int32Array {
  if (r.u(1)) throw new Error("subframe padding bit set");
  const type = r.u(6);
  let wasted = 0;
  if (r.u(1)) { wasted = r.unary() + 1; bps -= wasted; }
  const x = new Int32Array(n);
  if (type === 0) x.fill(r.s(bps));
  else if (type === 1) for (let i = 0; i < n; i++) x[i] = r.s(bps);
  else if (type >= 8 && type <= 12) {
    const order = type - 8;
    for (let i = 0; i < order; i++) x[i] = r.s(bps);
    residual(r, x, n, order);
    for (let i = order; i < n; i++) {
      const e = x[i];
      x[i] = order === 0 ? e : order === 1 ? e + x[i - 1] : order === 2 ? e + 2 * x[i - 1] - x[i - 2]
        : order === 3 ? e + 3 * x[i - 1] - 3 * x[i - 2] + x[i - 3] : e + 4 * x[i - 1] - 6 * x[i - 2] + 4 * x[i - 3] - x[i - 4];
    }
  } else if (type >= 32) {
    const order = type - 31;
    for (let i = 0; i < order; i++) x[i] = r.s(bps);
    const prec = r.u(4) + 1;
    if (prec === 16) throw new Error("invalid LPC precision");
    const shift = r.s(5), c = new Float64Array(order);
    for (let j = 0; j < order; j++) c[j] = r.s(prec);
    residual(r, x, n, order);
    const div = 2 ** shift;
    for (let i = order; i < n; i++) {
      let sum = 0;
      for (let j = 0; j < order; j++) sum += c[j] * x[i - 1 - j];
      x[i] += Math.floor(sum / div);
    }
  } else throw new Error(`reserved subframe type ${type}`);
  if (wasted) for (let i = 0; i < n; i++) x[i] *= 1 << wasted;
  return x;
}

export function decodeFlac(buf: Uint8Array): Flac {
  if (new TextDecoder().decode(buf.subarray(0, 4)) !== "fLaC") throw new Error("not FLAC");
  let p = 4, info: Omit<Flac, "data"> | undefined;
  for (let last = 0; !last; ) {
    if (p + 4 > buf.length) throw new Error("truncated FLAC metadata header");
    last = buf[p] >> 7;
    const type = buf[p] & 0x7f, len = (buf[p + 1] << 16) | (buf[p + 2] << 8) | buf[p + 3];
    if (p + 4 + len > buf.length) throw new Error("truncated FLAC metadata block");
    if (type === 0) {
      if (len !== 34) throw new Error("invalid FLAC STREAMINFO size");
      const b = buf.subarray(p + 4, p + 4 + len);
      info = {
        rate: (b[10] << 12) | (b[11] << 4) | (b[12] >> 4),
        channels: ((b[12] >> 1) & 7) + 1,
        bits: (((b[12] & 1) << 4) | (b[13] >> 4)) + 1,
        samples: (b[13] & 0xf) * 2 ** 32 + new DataView(b.buffer, b.byteOffset).getUint32(14),
        md5: Buffer.from(b.subarray(18, 34)).toString("hex"),
      };
    }
    p += 4 + len;
  }
  if (!info) throw new Error("no STREAMINFO");
  const data = Array.from({ length: info.channels }, () => (info!.bits <= 16 ? new Int16Array(info!.samples) : new Int32Array(info!.samples)));
  const r = new Bits(buf);
  r.p = p * 8;
  let at = 0;
  while (at < info.samples && (r.p >>> 3) < buf.length) {
    if (r.u(14) !== 0x3ffe) throw new Error(`lost frame sync at byte ${r.p >>> 3}`);
    r.u(2);
    const bsCode = r.u(4), srCode = r.u(4), chCode = r.u(4), ssCode = r.u(3);
    r.u(1);
    let lead = r.u(8); // UTF-8 style frame/sample number
    for (let mask = 0x80; lead & mask; mask >>= 1) if (mask !== 0x80) r.u(8);
    const n = bsCode === 1 ? 192 : bsCode <= 5 ? 576 << (bsCode - 2) : bsCode === 6 ? r.u(8) + 1 : bsCode === 7 ? r.u(16) + 1 : 256 << (bsCode - 8);
    if (srCode === 12) r.u(8); else if (srCode === 13 || srCode === 14) r.u(16);
    const bps = ssCode === 0 ? info.bits : [0, 8, 12, 0, 16, 20, 24, 32][ssCode];
    r.u(8); // CRC-8 (not checked; MD5 covers the output)
    const nch = chCode < 8 ? chCode + 1 : 2;
    const sub: Int32Array[] = [];
    for (let c = 0; c < nch; c++) sub.push(subframe(r, n, bps + ((chCode === 8 && c === 1) || (chCode === 9 && c === 0) || (chCode === 10 && c === 1) ? 1 : 0)));
    if (chCode === 8) for (let i = 0; i < n; i++) sub[1][i] = sub[0][i] - sub[1][i];
    else if (chCode === 9) for (let i = 0; i < n; i++) sub[0][i] = sub[0][i] + sub[1][i];
    else if (chCode === 10) for (let i = 0; i < n; i++) {
      const s = sub[1][i], m = sub[0][i] * 2 + (s & 1);
      sub[0][i] = (m + s) >> 1; sub[1][i] = (m - s) >> 1;
    }
    r.align(); r.u(16); // CRC-16
    for (let c = 0; c < nch; c++) data[c].set(sub[c].subarray(0, Math.min(n, info.samples - at)), at);
    at += n;
  }
  if (at < info.samples) throw new Error(`decoded ${at} of ${info.samples} samples`);
  return { ...info, data };
}

// MD5 of decoded audio as FLAC defines it: interleaved little-endian, ceil(bits/8) bytes per sample.
export function audioMd5(f: Flac): string {
  const bytes = Math.ceil(f.bits / 8), h = new Bun.CryptoHasher("md5"), CH = 1 << 16;
  const out = new Uint8Array(CH * f.channels * bytes);
  for (let at = 0; at < f.samples; at += CH) {
    const n = Math.min(CH, f.samples - at);
    let o = 0;
    for (let i = at; i < at + n; i++) for (let c = 0; c < f.channels; c++) {
      const v = f.data[c][i];
      for (let k = 0; k < bytes; k++) out[o++] = (v >> (8 * k)) & 0xff;
    }
    h.update(out.subarray(0, o));
  }
  return h.digest("hex");
}

if (import.meta.main) {
  let bad = 0;
  for (const path of process.argv.slice(2)) {
    const t0 = performance.now();
    const f = decodeFlac(new Uint8Array(await Bun.file(path).arrayBuffer()));
    const md5 = audioMd5(f), ok = md5 === f.md5;
    if (!ok) bad++;
    console.log(`${ok ? "ok  " : "BAD "} ${path}  ${f.samples} samples  ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  }
  process.exit(bad ? 1 : 0);
}
