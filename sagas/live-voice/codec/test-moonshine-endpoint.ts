// SPDX-License-Identifier: MIT
import type { MoonshineManifoldWebGpu } from "./moonshine-webgpu.ts";

/** Use a fresh, idle listener with endpoint enabled and at least 72 packets of capacity. */
export async function testMoonshineEndpoint(listener: MoonshineManifoldWebGpu) {
	const api = listener.endpoint;
	if (!api) throw new Error("Enable endpoint for this test");
	const packet = 1280;
	const pcm = Float32Array.from({ length: packet * 72 }, (_, i) =>
		0.23 * Math.sin(i * 0.137) + 0.17 * Math.cos(i * 0.039));
	function equal(a: Float32Array, b: Float32Array) {
		if (a.length !== b.length || !a.every((x, i) => Number.isFinite(x) && Object.is(x, b[i])))
			throw new Error("Changed endpoint result");
	}
	async function compare(n: number) {
		const wave = pcm.subarray(0, n * packet);
		const full = await api!.observe(wave);
		const next = await api!.update(wave);
		equal(full.latents, (await listener.encodeAudioToLatents(wave)).latents);
		equal(next.latents, full.latents);
		equal(next.features, full.features);
		if (full.features.length !== n * 3508 || full.latents.length !== n * 2304)
			throw new Error("Unexpected row shape");
		next.features.fill(NaN);
		next.latents.fill(NaN);
		return next.processed;
	}
	api.reset();
	try {
		await compare(68);
		if (await compare(68)) throw new Error("Recomputed identical input");
		for (let n = 69; n <= 72; n++) {
			const i = (n - 1) * packet - 1;
			pcm[i] = pcm[i]! + 0.01; // the resampler revises the last sample
			if ((await compare(n)) > 9) throw new Error("Lost rolling state");
		}
		pcm[33] = 0.7;
		if ((await compare(72)) !== 72) throw new Error("Reused an invalid prefix");
		await compare(13);
		const pending = api.update(pcm);
		api.reset();
		try {
			await pending;
			throw new Error("Accepted a cancelled result");
		} catch (e) {
			if (!(e instanceof DOMException && e.name === "AbortError")) throw e;
		}
		if ((await compare(70)) !== 70) throw new Error("Kept audio across calls");
	} finally {
		api.reset();
	}
}
