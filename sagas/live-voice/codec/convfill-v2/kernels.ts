// SPDX-License-Identifier: MIT
// ConvFill v2. Shared prefix and incremental decoder. FP16 matrices, FP32 reductions.
// The four-row projection and first-token reference follow @omri/siskin, art_90ab0769ad.

export type Input = readonly [GPUBuffer, string, string?, boolean?];
export type Add = (bindings: Input[], body: string, blocks: number, threads?: number, globals?: string) => void;
type Weight = (key: string) => GPUBuffer;

function out(buffer: GPUBuffer, type = "f32"): Input {
	return [buffer, "dst", type, true];
}

const sums = "var<workgroup> tmp: array<f32,64>;";
const reduce = `
	tmp[j] = s;
	workgroupBarrier();
	for (var r = 32u; r > 0u; r >>= 1u) {
		if (j < r) { tmp[j] += tmp[j + r]; }
		workgroupBarrier();
	}`;

export function kernels(add: Add, weight: Weight) {
	function norm(x: GPUBuffer, y: GPUBuffer, key: string, n: number, rows: number, ln = false, gelu = false) {
		const bindings: Input[] = [[x, "x"], out(y)];
		if (key) bindings.push([weight(key), "w"]);
		add(bindings, `
			let o = b * ${n}u;
			var avg = 0.;
			var s = 0.;
			${ln ? `
				for (var i = j; i < ${n}u; i += 64u) { s += x[o+i]; }
				${reduce}
				avg = tmp[0] / ${n}.;
				workgroupBarrier();
				s = 0.;` : ""}
			for (var i = j; i < ${n}u; i += 64u) {
				let a = x[o+i] - avg;
				s += a*a;
			}
			${reduce}
			let scale = inverseSqrt(tmp[0] / ${n}. + ${key ? "1e-5" : "1e-6"});
			for (var i = j; i < ${n}u; i += 64u) {
				var v = (x[o+i] - avg) * scale${key ? " * w[i]" : ""}${ln ? " + w[i+" + n + "u]" : ""};
				${gelu ? `
					let t = 1./(1. + 0.2316419 * abs(v));
					let p = 0.39894228 * exp(-v*v*.5) * t * (0.31938153 + t * (-0.356563782 +
						t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
					v *= select(p, 1.-p, v >= 0.);` : ""}
				dst[o+i] = v;
			}`, rows, 64, sums);
	}

	// W is input-major. Prefix projections reuse one weight for four adjacent rows.
	// Single-row decoding assigns eight lanes to different K ranges of each output.
	function project(x: GPUBuffer, y: GPUBuffer, key: string, k: number, n: number, rows: number,
		extra?: GPUBuffer, bias = false) {
		const cols = n / 4;
		const args: Input[] = [[x, "x"], [weight(key), "w", "vec4<f16>"], out(y, "vec4f")];
		if (extra) args.push([extra, "z", "vec4f"]);
		if (rows === 1) {
			add(args, `
				let col = b * 16u + j % 16u;
				var sum = vec4f(0.);
				for (var i = j / 16u; i < ${k}u; i += 8u) {
					sum += x[i] * vec4f(w[i * ${cols}u + col]);
				}
				partial[j] = sum;
				workgroupBarrier();
				if (j < 16u) {
					for (var i = 16u; i < 128u; i += 16u) { sum += partial[i+j]; }
					dst[col] = sum${extra ? " + z[col]" : ""};
				}`, cols / 16, 128, "var<workgroup> partial: array<vec4f,128>;");
			return;
		}
		add(args, `
			let col = g % ${cols}u;
			let row = 4u * (g / ${cols}u);
			var sum: array<vec4f,4>;
			for (var i = 0u; i < ${k}u; i++) {
				let w4 = vec4f(w[i * ${cols}u + col]);
				${[0, 1, 2, 3].map(r => `sum[${r}] += x[(row+${r}u) * ${k}u + i] * w4;`).join("\n")}
			}
			for (var r = 0u; r < 4u; r++) {
				let o = (row+r) * ${cols}u + col;
				dst[o] = sum[r]${extra ? (bias ? " + z[col]" : " + z[o]") : ""};
			}`, rows / 4 * cols / 16, 16);
	}

	// First 576 elements are Q. The next 192 + 192 are the three shared K and V heads.
	// pos[0] is the absolute position of row zero, pos[1] the last valid query row.
	function attend(q: GPUBuffer, kv: GPUBuffer, pos: GPUBuffer, y: GPUBuffer, rows: number) {
		add([[q, "q", "f32", true], [kv, "kv", "f32", true], [pos, "pos", "u32"]], `
			let t = b / 12u;
			let head = b % 12u;
			let i = t * 960u + head * 64u + j;
			let angle = f32(pos[0]+t) * pow(100000., -f32(j)/32.);
			let a = q[i];
			let c = q[i+32u];
			let lo = cos(angle)*a - sin(angle)*c;
			let hi = cos(angle)*c + sin(angle)*a;
			if (head < 9u) {
				q[i] = lo;
				q[i+32u] = hi;
			} else {
				let o = (pos[0]+t) * 384u + (head-9u)*64u + j;
				kv[o] = lo;
				kv[o+32u] = hi;
				kv[o+192u] = q[i+192u];
				kv[o+224u] = q[i+224u];
			}`, rows*12, 32);
		add([[q, "q"], [kv, "kv"], [pos, "pos", "u32"], out(y)], `
			let row = b / 9u;
			let t = pos[0] + row;
			let head = b % 9u;
			let channel = (head/3u) * 64u;
			if (j <= t) {
				var s = 0.;
				for (var i = 0u; i < 64u; i++) {
					s += q[row*960u + head*64u+i] * kv[j*384u+channel+i];
				}
				tmp[j] = s * 0.125;
			}
			workgroupBarrier();
			var peak = tmp[0];
			for (var i = 1u; i <= t; i++) { peak = max(peak, tmp[i]); }
			var den = 0.;
			var value = 0.;
			for (var i = 0u; i <= t; i++) {
				let p = exp(tmp[i]-peak);
				den += p;
				value += p * kv[i*384u+192u+channel+j];
			}
			dst[b*64u+j] = value/den;`, rows*9, 64, sums);
	}

	function head(x: GPUBuffer, pos: GPUBuffer, logits: GPUBuffer) {
		add([[x, "x", "vec4f"], [weight("head"), "w", "vec4<f16>"], [pos, "pos", "u32"], out(logits)], `
			var s = 0.;
			for (var i = j; i < 144u; i += 64u) {
				s += dot(x[pos[1]*144u+i], vec4f(w[b*144u+i]));
			}
			${reduce}
			if (j == 0u) { dst[b] = tmp[0]; }`, 49152, 64, sums);
	}
	return { norm, project, attend, head };
}
