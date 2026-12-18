// Minimal FLAC decoder in plain TypeScript (no ffmpeg/wasm). Decodes 16-bit (or <=24-bit) FLAC to
// Int16 (<=16-bit) or Int32 samples per channel, either into a full buffer (`decodeFlac`) or
// frame-by-frame (`openFlacStream`). Correctness check: STREAMINFO carries the MD5 of the decoded
// audio, and `bun flac.ts FILE...` streams each file and compares against it.

export type FlacInfo = { rate: number; channels: number; bits: number; samples: number; md5: string };
export type Flac = FlacInfo & { data: (Int16Array | Int32Array)[] };
export type FlacChunkSource = (dst: Uint8Array, offset: number, length: number) => number;
export type FlacFrame = { channels: Int32Array[]; count: number; offset: number };
export type FlacStream = { readonly info: FlacInfo; nextFrame(): FlacFrame | null };

const STREAM_BUF_BYTES = 256 * 1024;
const STREAM_REFILL_TARGET = 64 * 1024;

class StreamBits {
  private b = new Uint8Array(STREAM_BUF_BYTES);
  private valid = 0;
  private baseByte = 0;
  private eof = false;
  p = 0; // bit position within `b`

  constructor(private readonly readChunk: FlacChunkSource) {}

  get bytePos(): number {
    return this.baseByte + (this.p >>> 3);
  }

  private fill(minBytes: number): void {
    const byteOff = this.p >>> 3;
    if (this.valid - byteOff >= minBytes) return;
    if (byteOff > 0) {
      const rem = this.valid - byteOff;
      if (rem > 0) this.b.copyWithin(0, byteOff, this.valid);
      this.valid = rem;
      this.baseByte += byteOff;
      this.p &= 7;
    }
    if (minBytes > this.b.length) {
      let cap = this.b.length;
      while (cap < minBytes) cap *= 2;
      const next = new Uint8Array(cap);
      next.set(this.b.subarray(0, this.valid));
      this.b = next;
    }
    const target = Math.min(this.b.length, Math.max(minBytes, STREAM_REFILL_TARGET));
    while (!this.eof && this.valid < target) {
      const n = this.readChunk(this.b, this.valid, this.b.length - this.valid);
      if (n <= 0) {
        this.eof = true;
        break;
      }
      this.valid += n;
    }
  }

  hasMoreBytes(): boolean {
    const byteOff = this.p >>> 3;
    if (byteOff < this.valid) return true;
    if (this.eof) return false;
    this.fill(1);
    return (this.p >>> 3) < this.valid;
  }

  readBytes(len: number, errMsg: string): Uint8Array {
    this.align();
    if ((this.p >>> 3) + len > this.valid && !this.eof) this.fill(len);
    const byteOff = this.p >>> 3;
    if (byteOff + len > this.valid) throw new Error(errMsg);
    const out = this.b.slice(byteOff, byteOff + len);
    this.p += len * 8;
    return out;
  }

  skipBytes(len: number, errMsg: string): void {
    this.align();
    let left = len;
    while (left > 0) {
      const byteOff = this.p >>> 3;
      const avail = this.valid - byteOff;
      if (avail === 0) {
        if (this.eof) throw new Error(errMsg);
        this.fill(Math.min(left, STREAM_REFILL_TARGET));
        if (this.valid - (this.p >>> 3) === 0) throw new Error(errMsg);
        continue;
      }
      const take = avail < left ? avail : left;
      this.p += take * 8;
      left -= take;
    }
  }

  u(n: number): number {
    if (n === 0) return 0;
    const byteIdx = this.p >>> 3;
    const need = ((this.p & 7) + n + 7) >>> 3;
    if (byteIdx + need > this.valid) {
      if (!this.eof) this.fill(need);
      if (this.p + n > this.valid * 8) throw new Error("truncated FLAC frame");
    }
    let v = 0;
    let rem = n;
    while (rem > 0) {
      const off = this.p & 7;
      const take = 8 - off < rem ? 8 - off : rem;
      v = v * (1 << take) + ((this.b[this.p >>> 3]! >>> (8 - off - take)) & ((1 << take) - 1));
      this.p += take;
      rem -= take;
    }
    return v;
  }

  s(n: number): number {
    const v = this.u(n);
    return n && v >= 2 ** (n - 1) ? v - 2 ** n : v;
  }

  unary(): number { // count zeros up to the next 1, consuming the 1
    let z = 0;
    while (true) {
      let byteIdx = this.p >>> 3;
      if (byteIdx >= this.valid) {
        if (this.eof) throw new Error("truncated FLAC unary code");
        this.fill(1);
        byteIdx = this.p >>> 3;
        if (byteIdx >= this.valid) throw new Error("truncated FLAC unary code");
      }
      const off = this.p & 7;
      const byte = (this.b[byteIdx]! << off) & 0xff;
      if (byte) {
        const lz = Math.clz32(byte) - 24;
        this.p += lz + 1;
        return z + lz;
      }
      z += 8 - off;
      this.p += 8 - off;
    }
  }

  align(): void {
    this.p = (this.p + 7) & ~7;
  }
}

function residual(r: StreamBits, out: Int32Array, n: number, order: number) {
  const method = r.u(2);
  if (method > 1) throw new Error("reserved residual coding method");
  const pbits = method ? 5 : 4, esc = method ? 31 : 15, porder = r.u(4);
  let i = order;
  for (let part = 0; part < 1 << porder; part++) {
    const cnt = (n >> porder) - (part ? 0 : order);
    if (cnt < 0) throw new Error("invalid FLAC residual partition");
    const k = r.u(pbits);
    if (k === esc) { const nb = r.u(5); for (let j = 0; j < cnt; j++) out[i++] = r.s(nb); continue; }
    for (let j = 0; j < cnt; j++) {
      const v = r.unary() * 2 ** k + r.u(k);
      out[i++] = v % 2 ? -(v + 1) / 2 : v / 2;
    }
  }
}

function subframe(r: StreamBits, n: number, bps: number): Int32Array {
  if (r.u(1)) throw new Error("subframe padding bit set");
  const type = r.u(6);
  let wasted = 0;
  if (r.u(1)) { wasted = r.unary() + 1; bps -= wasted; }
  const x = new Int32Array(n);
  if (type === 0) x.fill(r.s(bps));
  else if (type === 1) for (let i = 0; i < n; i++) x[i] = r.s(bps);
  else if (type >= 8 && type <= 12) {
    const order = type - 8;
    if (order > n) throw new Error("invalid FLAC predictor order");
    for (let i = 0; i < order; i++) x[i] = r.s(bps);
    residual(r, x, n, order);
    for (let i = order; i < n; i++) {
      const e = x[i];
      x[i] = order === 0 ? e : order === 1 ? e + x[i - 1] : order === 2 ? e + 2 * x[i - 1] - x[i - 2]
        : order === 3 ? e + 3 * x[i - 1] - 3 * x[i - 2] + x[i - 3] : e + 4 * x[i - 1] - 6 * x[i - 2] + 4 * x[i - 3] - x[i - 4];
    }
  } else if (type >= 32) {
    const order = type - 31;
    if (order > n) throw new Error("invalid FLAC predictor order");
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

export function openFlacStream(readChunk: FlacChunkSource): FlacStream {
  const r = new StreamBits(readChunk);
  const magic = r.readBytes(4, "not FLAC");
  if (magic[0] !== 0x66 || magic[1] !== 0x4c || magic[2] !== 0x61 || magic[3] !== 0x43) {
    throw new Error("not FLAC");
  }
  let parsedInfo: FlacInfo | undefined;
  for (let last = 0; !last; ) {
    const hdr = r.readBytes(4, "truncated FLAC metadata header");
    last = hdr[0]! >> 7;
    const type = hdr[0]! & 0x7f;
    const len = (hdr[1]! << 16) | (hdr[2]! << 8) | hdr[3]!;
    if (type === 0) {
      if (len !== 34) throw new Error("invalid FLAC STREAMINFO size");
      const b = r.readBytes(34, "truncated FLAC metadata block");
      let md5 = "";
      for (let i = 18; i < 34; i++) md5 += b[i]!.toString(16).padStart(2, "0");
      parsedInfo = {
        rate: (b[10]! << 12) | (b[11]! << 4) | (b[12]! >> 4),
        channels: ((b[12]! >> 1) & 7) + 1,
        bits: (((b[12]! & 1) << 4) | (b[13]! >> 4)) + 1,
        samples: (b[13]! & 0xf) * 2 ** 32 + new DataView(b.buffer, b.byteOffset).getUint32(14),
        md5,
      };
    } else {
      r.skipBytes(len, "truncated FLAC metadata block");
    }
  }
  if (!parsedInfo) throw new Error("no STREAMINFO");
  const info = parsedInfo;
  let at = 0;

  return {
    info,
    nextFrame(): FlacFrame | null {
      if (at >= info.samples) return null;
      if (!r.hasMoreBytes()) throw new Error(`decoded ${at} of ${info.samples} samples`);
      const syncByte = r.bytePos;
      if (r.u(14) !== 0x3ffe) throw new Error(`lost frame sync at byte ${syncByte}`);
      r.u(2);
      const bsCode = r.u(4), srCode = r.u(4), chCode = r.u(4), ssCode = r.u(3);
      r.u(1);
      let lead = r.u(8); // UTF-8 style frame/sample number
      for (let mask = 0x80; lead & mask; mask >>= 1) if (mask !== 0x80) r.u(8);
      if (bsCode === 0) throw new Error("reserved FLAC block size");
      const n = bsCode === 1 ? 192 : bsCode <= 5 ? 576 << (bsCode - 2) : bsCode === 6 ? r.u(8) + 1 : bsCode === 7 ? r.u(16) + 1 : 256 << (bsCode - 8);
      if (srCode === 12) r.u(8); else if (srCode === 13 || srCode === 14) r.u(16);
      const bps = ssCode === 0 ? info.bits : [0, 8, 12, 0, 16, 20, 24, 32][ssCode]!;
      if (!bps) throw new Error(`reserved FLAC sample size code ${ssCode}`);
      r.u(8); // CRC-8 (not checked; MD5 covers the output)
      const nch = chCode < 8 ? chCode + 1 : 2;
      if (nch !== info.channels) throw new Error(`FLAC frame channel count ${nch} != STREAMINFO ${info.channels}`);
      const sub: Int32Array[] = [];
      for (let c = 0; c < nch; c++) sub.push(subframe(r, n, bps + ((chCode === 8 && c === 1) || (chCode === 9 && c === 0) || (chCode === 10 && c === 1) ? 1 : 0)));
      if (chCode === 8) for (let i = 0; i < n; i++) sub[1]![i] = sub[0]![i]! - sub[1]![i]!;
      else if (chCode === 9) for (let i = 0; i < n; i++) sub[0]![i] = sub[0]![i]! + sub[1]![i]!;
      else if (chCode === 10) for (let i = 0; i < n; i++) {
        const s = sub[1]![i]!, m = sub[0]![i]! * 2 + (s & 1);
        sub[0]![i] = (m + s) >> 1; sub[1]![i] = (m - s) >> 1;
      }
      r.align(); r.u(16); // CRC-16
      const count = Math.min(n, info.samples - at);
      const offset = at;
      at += count;
      return { channels: sub, count, offset };
    },
  };
}

export function decodeFlac(buf: Uint8Array): Flac {
  let pos = 0;
  const stream = openFlacStream((dst, off, len) => {
    const take = Math.min(len, buf.length - pos);
    if (take <= 0) return 0;
    dst.set(buf.subarray(pos, pos + take), off);
    pos += take;
    return take;
  });
  const { info } = stream;
  const data = Array.from({ length: info.channels }, () => (info.bits <= 16 ? new Int16Array(info.samples) : new Int32Array(info.samples)));
  for (let frame = stream.nextFrame(); frame !== null; frame = stream.nextFrame()) {
    for (let c = 0; c < info.channels; c++) {
      data[c]!.set(frame.channels[c]!.subarray(0, frame.count), frame.offset);
    }
  }
  return { ...info, data };
}

// MD5 of decoded audio as FLAC defines it: interleaved little-endian, ceil(bits/8) bytes per sample.
export function streamAudioMd5(stream: FlacStream): string {
  const { info } = stream;
  const bytes = Math.ceil(info.bits / 8);
  const h = new Bun.CryptoHasher("md5");
  let scratch = new Uint8Array(65536 * info.channels * bytes);
  for (let frame = stream.nextFrame(); frame !== null; frame = stream.nextFrame()) {
    const need = frame.count * info.channels * bytes;
    if (need > scratch.length) scratch = new Uint8Array(need);
    let o = 0;
    for (let i = 0; i < frame.count; i++) {
      for (let c = 0; c < info.channels; c++) {
        const v = frame.channels[c]![i]!;
        for (let k = 0; k < bytes; k++) scratch[o++] = (v >> (8 * k)) & 0xff;
      }
    }
    h.update(scratch.subarray(0, o));
  }
  return h.digest("hex");
}

export function audioMd5(f: Flac): string {
  const bytes = Math.ceil(f.bits / 8), h = new Bun.CryptoHasher("md5"), CH = 1 << 16;
  const out = new Uint8Array(CH * f.channels * bytes);
  for (let at = 0; at < f.samples; at += CH) {
    const n = Math.min(CH, f.samples - at);
    let o = 0;
    for (let i = at; i < at + n; i++) for (let c = 0; c < f.channels; c++) {
      const v = f.data[c]![i]!;
      for (let k = 0; k < bytes; k++) out[o++] = (v >> (8 * k)) & 0xff;
    }
    h.update(out.subarray(0, o));
  }
  return h.digest("hex");
}

if (import.meta.main) {
  const { closeSync, openSync, readSync } = await import("node:fs");
  let bad = 0;
  for (const path of process.argv.slice(2)) {
    const t0 = performance.now();
    const fd = openSync(path, "r");
    try {
      const stream = openFlacStream((dst, off, len) => readSync(fd, dst, off, len, null));
      const md5 = streamAudioMd5(stream), ok = md5 === stream.info.md5;
      if (!ok) bad++;
      console.log(`${ok ? "ok  " : "BAD "} ${path}  ${stream.info.samples} samples  ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    } finally {
      closeSync(fd);
    }
  }
  process.exit(bad ? 1 : 0);
}
