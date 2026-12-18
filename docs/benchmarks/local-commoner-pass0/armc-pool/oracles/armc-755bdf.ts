import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "sagas/live-voice/app/bench.ts");
	const dec = m.pcm16Base64ToFloat32, enc = m.float32ToPcm16Base64;
	assert(typeof dec === "function" && typeof enc === "function", "Missing exports");
	const b64 = (n: number, f = (i: number) => (i * 37) % 65536 - 32768) => { const b = Buffer.alloc(n * 2); for (let i = 0; i < n; i++) b.writeInt16LE(f(i), i * 2); return b.toString("base64"); };
	// Valid input decodes exactly.
	const out = dec(b64(1920), 1920);
	assert(out instanceof Float32Array && out.length === 1920, "wrong output type/length");
	for (const i of [0, 1, 500, 1919]) assert(out[i] === (((i * 37) % 65536 - 32768) / 32768), `sample ${i} wrong`);
	const rt = dec(enc(Float32Array.from([0, 0.5, -0.5, 0.25])), 4);
	assert(Math.abs(rt[1]! - 0.5) < 1e-3 && Math.abs(rt[2]! + 0.5) < 1e-3, "round trip broken");
	const throws = (f: () => unknown, what: string) => { try { f(); } catch (e) { assert(e instanceof Error, `${what}: not an Error`); return; } throw new Error(`${what}: accepted`); };
	throws(() => dec(b64(1919), 1920), "one sample short");
	throws(() => dec(b64(1921), 1920), "one sample long");
	throws(() => dec("", 1920), "empty");
	throws(() => dec(b64(960), 1920), "half");
	throws(() => dec(b64(3840), 1920), "double");
	throws(() => dec(Buffer.alloc(3839).toString("base64"), 1920), "odd byte count");
}
