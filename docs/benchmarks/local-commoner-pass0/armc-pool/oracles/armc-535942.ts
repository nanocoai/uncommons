import { assert } from "../lib.ts";
import fs from "node:fs"; import os from "node:os"; import path from "node:path"; import { spawnSync } from "node:child_process";
export default async function (wt: string) {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "armc535942-"));
	try {
		const script = path.join(wt, "sagas/live-voice/eval/run-eval.ts");
		const bun = (...a: string[]) => spawnSync("bun", [script, ...a], { encoding: "utf8", timeout: 30000, maxBuffer: 1 << 26 });
		const fx = path.join(dir, "fx"), outs = path.join(dir, "outs");
		let r = bun("fixtures", "--out", fx, "--per-level", "1"); assert(r.status === 0, `fixtures failed: ${r.stderr.slice(0, 200)}`);
		r = bun("respond", "--responder", "ideal", "--fixtures", fx, "--out", outs); assert(r.status === 0, `respond failed: ${r.stderr.slice(0, 200)}`);
		const files = fs.readdirSync(outs).filter((f) => f.endsWith(".wav")).sort(); assert(files.length >= 2, "no outputs");
		const target = path.join(outs, files[0]!), clean = fs.readFileSync(target);
		const base = bun("score", "--fixtures", fx, "--outputs", outs); assert(base.status === 0 && base.stdout.length > 10, "clean score failed");
		const pcm = clean.subarray(44), SRATE = 16000, C = 2;
		type O = { tag?: number; bits?: number; align?: number; data?: Buffer; pre?: Buffer; ext?: boolean; riffDelta?: number; dataLenDelta?: number; cut?: number };
		const mk = (o: O = {}) => {
			const tag = o.tag ?? 1, bits = o.bits ?? 16, data = o.data ?? pcm, align = o.align ?? C * bits / 8;
			const fmtLen = o.ext ? 40 : 16, fmt = Buffer.alloc(8 + fmtLen);
			fmt.write("fmt ", 0); fmt.writeUInt32LE(fmtLen, 4); fmt.writeUInt16LE(o.ext ? 0xfffe : tag, 8); fmt.writeUInt16LE(C, 10);
			fmt.writeUInt32LE(SRATE, 12); fmt.writeUInt32LE(SRATE * C * bits / 8, 16); fmt.writeUInt16LE(align, 20); fmt.writeUInt16LE(bits, 22);
			if (o.ext) { fmt.writeUInt16LE(22, 24); fmt.writeUInt16LE(bits, 26); fmt.writeUInt32LE(3, 28); Buffer.from("0100000000001000800000aa00389b71", "hex").copy(fmt, 32); }
			const dh = Buffer.alloc(8); dh.write("data", 0); dh.writeUInt32LE(data.length + (o.dataLenDelta ?? 0), 4);
			const pad = data.length & 1 ? Buffer.alloc(1) : Buffer.alloc(0);
			const body = Buffer.concat([Buffer.from("WAVE"), fmt, o.pre ?? Buffer.alloc(0), dh, data, pad]);
			const h = Buffer.alloc(8); h.write("RIFF", 0); h.writeUInt32LE(body.length + (o.riffDelta ?? 0), 4);
			const all = Buffer.concat([h, body]); return o.cut ? all.subarray(0, all.length - o.cut) : all;
		};
		const score = (buf: Buffer) => { fs.writeFileSync(target, buf); return bun("score", "--fixtures", fx, "--outputs", outs); };
		const good = (name: string, buf: Buffer, same = true) => { const s = score(buf); assert(s.status === 0, `${name}: rejected: ${s.stderr.slice(0, 200)}`); if (same) assert(s.stdout === base.stdout, `${name}: score changed`); };
		const bad = (name: string, buf: Buffer) => { const s = score(buf); assert(s.status !== 0 && s.stdout.trim() === "", `${name}: accepted (status ${s.status})`); };
		// Valid variants.
		good("rebuilt pcm16", mk());
		good("extensible pcm16", mk({ ext: true }));
		const meta = Buffer.concat([Buffer.from("LIST"), Buffer.from([3, 0, 0, 0]), Buffer.from("abc"), Buffer.alloc(1)]);
		good("odd metadata chunk with pad", mk({ pre: meta }));
		const f32 = Buffer.alloc(pcm.length * 2); for (let i = 0; i < pcm.length / 2; i++) f32.writeFloatLE(pcm.readInt16LE(i * 2) / 32768, i * 4);
		good("float32", mk({ tag: 3, bits: 32, data: f32 }), false);
		// Broken variants.
		bad("RIFF size beyond file", mk({ cut: 2 }));
		bad("odd cut", mk({ cut: 1 }));
		bad("riff larger than file", mk({ riffDelta: 64 }));
		bad("data chunk larger than file", mk({ dataLenDelta: 400 }));
		const mis = pcm.subarray(0, pcm.length - 2);
		bad("partial frame", mk({ data: mis }));
		bad("blockAlign mismatch", mk({ align: 2 }));
		bad("adpcm tag with 16 bits", mk({ tag: 2 }));
		bad("24-bit", mk({ bits: 24, data: Buffer.alloc(pcm.length / 2 * 3) }));
		const nan = Buffer.from(f32); nan.writeFloatLE(NaN, 8);
		bad("float NaN", mk({ tag: 3, bits: 32, data: nan }));
		good("restored original", clean);
	} finally { fs.rmSync(dir, { recursive: true, force: true }); }
}
