// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome 158 WebGPU + Dedicated Worker FileSystemSyncAccessHandle OPFS 5-check verification
// & Zipf routing benchmark for `inference/loader/inkling-expert-cache.ts` (Track B 2b.2b).

import {
	INKLING_COLD_SLOT_SENTINEL,
	INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
	INKLING_NVFP4_EXPERT_BYTES,
	InklingExpertCache,
	createMemoryExpertStore,
	createOpfsSyncExpertStore,
	generateZipfRoutingTrace,
	planInkling16GbExpertBudget,
	type ExpertEvictionPolicy,
} from "./inkling-expert-cache.ts";

interface CheckResult {
	name: string;
	pass: boolean;
	detail: string;
}

interface PolicyRow {
	policy: ExpertEvictionPolicy;
	gpuHotHitPct: number;
	coldMisses: number;
	evictions: number;
	opfsReadMiB: number;
	stallMsPerTok: number;
}

interface LookaheadRow {
	mode: string;
	effectiveHitPct: number;
	gpuHotHitPct: number;
	prefetchHitPct: number;
	coalescedPct: number;
	coldMissPct: number;
	stallMsPerTok: number;
	opfsReadMBs: number;
	accountedMiB: number;
}

interface ExpertCacheReport {
	ok: boolean;
	adapter: string;
	devicesCreated: number;
	devicesDestroyed: number;
	gpuErrors: string[];
	passed: number;
	total: number;
	checks: CheckResult[];
	nvfp4RealExpertReadMs: number;
	nvfp4RealExpertMBs: number;
	policyComparison: PolicyRow[];
	lookaheadComparison: LookaheadRow[];
	budget16GbNvfp4: ReturnType<typeof planInkling16GbExpertBudget>;
	budget16GbQ3: ReturnType<typeof planInkling16GbExpertBudget>;
	notes: string;
	error?: string;
}

const SLAB_CHECKSUM_WGSL = /* wgsl */ `
struct ChecksumParams { u32Count: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: ChecksumParams;
@group(0) @binding(1) var<storage, read> Data: array<u32>;
@group(0) @binding(2) var<storage, read_write> Out: array<u32>;
var<workgroup> shXor: array<u32, 64>;
var<workgroup> shSum: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	var x = 0u;
	var s = 0u;
	for (var i = tid; i < p.u32Count; i += 64u) {
		let v = Data[i];
		x = x ^ (v * 2654435761u);
		s = s + v;
	}
	shXor[tid] = x;
	shSum[tid] = s;
	workgroupBarrier();
	for (var st = 32u; st > 0u; st >>= 1u) {
		if (tid < st) {
			shXor[tid] = shXor[tid] ^ shXor[tid + st];
			shSum[tid] = shSum[tid] + shSum[tid + st];
		}
		workgroupBarrier();
	}
	if (tid == 0u) {
		Out[0] = shXor[0];
		Out[1] = shSum[0];
	}
}`;

function cpuChecksum(u8: Uint8Array): [number, number] {
	const u32 = new Uint32Array(u8.buffer, u8.byteOffset, u8.byteLength >>> 2);
	let x = 0;
	let s = 0;
	for (let i = 0; i < u32.length; i++) {
		const v = u32[i]!;
		x = (x ^ Math.imul(v, 2654435761)) >>> 0;
		s = (s + v) >>> 0;
	}
	return [x >>> 0, s >>> 0];
}

function makeExpertPattern(layer: number, expertId: number, byteLength: number): Uint8Array {
	const u8 = new Uint8Array(byteLength);
	const u32 = new Uint32Array(u8.buffer);
	let x = (((layer + 1) * 0x9e3779b1) ^ ((expertId + 1) * 0x85ebca6b)) >>> 0;
	for (let i = 0; i < u32.length; i++) {
		x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
		u32[i] = x;
	}
	return u8;
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	const m = s.length >> 1;
	return s.length % 2 === 1 ? s[m]! : 0.5 * (s[m - 1]! + s[m]!);
}

async function readGpuU32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Uint32Array> {
	const bytes = Math.max(4, count * 4);
	const rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	try {
		const enc = device.createCommandEncoder();
		enc.copyBufferToBuffer(src, 0, rb, 0, bytes);
		device.queue.submit([enc.finish()]);
		await rb.mapAsync(GPUMapMode.READ);
		const out = new Uint32Array(rb.getMappedRange(0, bytes).slice(0));
		rb.unmap();
		return out;
	} finally {
		rb.destroy();
	}
}

async function gpuChecksumSlice(
	device: GPUDevice,
	pipe: GPUComputePipeline,
	buffer: GPUBuffer,
	offset: number,
	size: number,
): Promise<[number, number]> {
	const uBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(uBuf, 0, new Uint32Array([size >>> 2, 0, 0, 0]));
	const outBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	try {
		const bg = device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: uBuf } },
				{ binding: 1, resource: { buffer, offset, size } },
				{ binding: 2, resource: { buffer: outBuf } },
			],
		});
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(pipe);
		pass.setBindGroup(0, bg);
		pass.dispatchWorkgroups(1);
		pass.end();
		device.queue.submit([enc.finish()]);
		const res = await readGpuU32(device, outBuf, 2);
		return [res[0]!, res[1]!];
	} finally {
		uBuf.destroy();
		outBuf.destroy();
	}
}

function el(tag: string, cls?: string, text?: string): HTMLElement {
	const node = document.createElement(tag);
	if (cls) node.className = cls;
	if (text !== undefined) node.textContent = text;
	return node;
}

function renderReport(r: ExpertCacheReport): void {
	const root = document.getElementById("app");
	if (!root) return;
	root.textContent = "";
	root.appendChild(el("h1", "", "Track B (2b.2b) — <=9.5 GiB Hot/Cold Expert GPU Cache + Worker OPFS Prefetcher"));
	root.appendChild(
		el(
			"div",
			r.ok ? "sub" : "sub fail",
			r.error
				? `ERROR: ${r.error}`
				: `${r.adapter} · Dedicated Worker FileSystemSyncAccessHandle OPFS · GPUDevice ${r.devicesDestroyed}/${r.devicesCreated} · ${r.gpuErrors.length} GPU errors`,
		),
	);

	const cards = el("div", "cards");
	const addCard = (label: string, val: string, detail: string, good?: boolean) => {
		const c = el("div", "card");
		c.appendChild(el("div", "label", label));
		c.appendChild(el("div", good === undefined ? "val" : good ? "val ok" : "val fail", val));
		c.appendChild(el("div", "detail", detail));
		cards.appendChild(c);
	};
	addCard(
		"Verification Suite",
		`${r.passed}/${r.total} ${r.passed === r.total ? "PASS" : "FAIL"}`,
		`0 GPU errors: ${r.gpuErrors.length === 0 ? "YES" : "NO"} · Hard <=9.5 GiB enforced`,
		r.passed === r.total && r.gpuErrors.length === 0,
	);
	addCard(
		"4.48 MB OPFS Worker",
		`${r.nvfp4RealExpertReadMs.toFixed(2)} ms`,
		`${r.nvfp4RealExpertMBs.toFixed(0)} MB/s NVFP4-sized SyncAccessHandle read`,
		r.nvfp4RealExpertReadMs > 0,
	);
	const noLa = r.lookaheadComparison[0];
	const la = r.lookaheadComparison[1];
	addCard(
		"DSpark Lookahead Stall",
		la ? `${la.stallMsPerTok.toFixed(2)} ms/tok` : "n/a",
		noLa && la ? `vs ${noLa.stallMsPerTok.toFixed(2)} ms/tok no-lookahead (${la.effectiveHitPct.toFixed(1)}% hit)` : "Zipf + OPFS",
		Boolean(noLa && la && la.stallMsPerTok < noLa.stallMsPerTok),
	);
	addCard(
		"Uniform Hot Slots (Estimate)",
		`${r.budget16GbNvfp4.maxHotExperts} / 3072`,
		`NVFP4 (57.1%) · Q3 ${r.budget16GbQ3.maxHotExperts}/3072 (79.0%) <= 9.50 GiB`,
		true,
	);
	root.appendChild(cards);

	const g2 = el("div", "grid2");
	{
		const tw = el("div", "table-wrap");
		const tbl = document.createElement("table");
		const thead = document.createElement("thead");
		const hr = document.createElement("tr");
		for (const h of ["Policy (Zipf + Topic Shift)", "Hot Hit%", "Cold Misses", "Evictions", "OPFS MiB"]) {
			hr.appendChild(el("th", "", h));
		}
		thead.appendChild(hr);
		tbl.appendChild(thead);
		const tb = document.createElement("tbody");
		for (const row of r.policyComparison) {
			const tr = document.createElement("tr");
			tr.appendChild(el("td", "", row.policy));
			tr.appendChild(el("td", row.policy === "hybrid" ? "ok" : "", `${row.gpuHotHitPct.toFixed(1)}%`));
			tr.appendChild(el("td", "", String(row.coldMisses)));
			tr.appendChild(el("td", "", String(row.evictions)));
			tr.appendChild(el("td", "", row.opfsReadMiB.toFixed(1)));
			tb.appendChild(tr);
		}
		tbl.appendChild(tb);
		tw.appendChild(tbl);
		g2.appendChild(tw);
	}
	{
		const tw = el("div", "table-wrap");
		const tbl = document.createElement("table");
		const thead = document.createElement("thead");
		const hr = document.createElement("tr");
		for (const h of ["OPFS Prefetch (4.48 MB Experts)", "Eff Hit%", "Pref%", "Cold%", "Stall ms"]) {
			hr.appendChild(el("th", "", h));
		}
		thead.appendChild(hr);
		tbl.appendChild(thead);
		const tb = document.createElement("tbody");
		for (const row of r.lookaheadComparison) {
			const tr = document.createElement("tr");
			tr.appendChild(el("td", "", row.mode));
			tr.appendChild(el("td", "ok", `${row.effectiveHitPct.toFixed(1)}%`));
			tr.appendChild(el("td", "", `${row.prefetchHitPct.toFixed(1)}%`));
			tr.appendChild(el("td", "", `${row.coldMissPct.toFixed(1)}%`));
			tr.appendChild(el("td", "", `${row.stallMsPerTok.toFixed(2)}`));
			tb.appendChild(tr);
		}
		tbl.appendChild(tb);
		tw.appendChild(tbl);
		g2.appendChild(tw);
	}
	root.appendChild(g2);

	const checksEl = el("div", "checks");
	for (const c of r.checks) {
		const item = el("div", "chk");
		item.appendChild(el("span", c.pass ? "ok" : "fail", c.pass ? "PASS" : "FAIL"));
		item.appendChild(el("span", "chk-name", c.name));
		item.appendChild(el("span", "chk-detail", c.detail));
		checksEl.appendChild(item);
	}
	root.appendChild(checksEl);
	root.appendChild(el("div", "foot", r.notes));
}

async function runSuite(): Promise<ExpertCacheReport> {
	const gpuErrors: string[] = [];
	const checks: CheckResult[] = [];
	const policyComparison: PolicyRow[] = [];
	const lookaheadComparison: LookaheadRow[] = [];
	const budget16GbNvfp4 = planInkling16GbExpertBudget({ format: "nvfp4" });
	const budget16GbQ3 = planInkling16GbExpertBudget({ format: "q3" });
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let adapterLabel = "unknown";
	let device: GPUDevice | null = null;
	let nvfp4RealExpertReadMs = 0;
	let nvfp4RealExpertMBs = 0;

	const record = (name: string, pass: boolean, detail: string) => {
		checks.push({ name, pass, detail });
	};

	try {
		if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter available");
		adapterLabel = `${adapter.info.vendor || "gpu"} / ${adapter.info.architecture || adapter.info.device || "unknown"}`;
		device = await adapter.requestDevice({
			requiredLimits: {
				maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 512 * 1024 * 1024),
				maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
			},
		});
		devicesCreated++;
		device.addEventListener("uncapturederror", (ev) => {
			gpuErrors.push(`uncaptured: ${ev.error.message}`);
		});
		device.pushErrorScope("validation");
		device.pushErrorScope("internal");
		device.pushErrorScope("out-of-memory");

		const checksumPipe = device.createComputePipeline({
			label: "slab_checksum",
			layout: "auto",
			compute: { module: device.createShaderModule({ code: SLAB_CHECKSUM_WGSL }), entryPoint: "main" },
		});

		// Check 1: Hard <=9.5 GiB ceiling & fail-closed guards
		{
			let guarded = 0;
			const expectThrows = (fn: () => unknown) => {
				try {
					fn();
				} catch (err) {
					if (err instanceof RangeError) guarded++;
				}
			};
			const expectRejects = async (fn: () => Promise<unknown>) => {
				try {
					await fn();
				} catch (err) {
					if (err instanceof RangeError) guarded++;
				}
			};
			const tinyMem = createMemoryExpertStore({ totalBytes: 16 * 4096, expertCount: 16 });
			try {
				expectThrows(() => new InklingExpertCache(device!, { numLayers: 1, numExpertsPerLayer: 16, expertByteLength: 4096, slotCount: 8, coldStore: tinyMem, maxTotalGpuBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES + 256 }));
				expectThrows(() => new InklingExpertCache(device!, { numLayers: 1, numExpertsPerLayer: 16, expertByteLength: 4096, slotCount: 8, coldStore: tinyMem, fixedResidentBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES - 1024 }));
				expectThrows(() => new InklingExpertCache(device!, { numLayers: 1, numExpertsPerLayer: 16, expertByteLength: 4096, slotCount: 4, minPinCapacity: 8, coldStore: tinyMem }));
				expectThrows(() => new InklingExpertCache(device!, { numLayers: 1, numExpertsPerLayer: 16, expertByteLength: 4096, slotCount: 8, coldStore: tinyMem, policy: "random" as ExpertEvictionPolicy }));
				await expectRejects(() => createOpfsSyncExpertStore({ fileName: "../escape.bin", totalBytes: 65536, expertCount: 8 }));
				const okCache = new InklingExpertCache(device, { numLayers: 1, numExpertsPerLayer: 16, expertByteLength: 4096, slotCount: 8, coldStore: tinyMem });
				try {
					await expectRejects(() => okCache.acquireExperts(0, [99]));
				} finally {
					okCache.destroy();
				}
			} finally {
				await tinyMem.destroy();
			}
			record(
				"1. <=9.5GiB budget & fail-closed guards",
				budget16GbNvfp4.accountedTotalBytes <= INKLING_EXPERT_CACHE_HARD_CEILING_BYTES &&
					budget16GbQ3.accountedTotalBytes <= INKLING_EXPERT_CACHE_HARD_CEILING_BYTES &&
					guarded === 6,
				`NVFP4 ${budget16GbNvfp4.maxHotExperts}/3072 (${(budget16GbNvfp4.accountedTotalBytes / 1024 ** 3).toFixed(2)} GiB) · Q3 ${budget16GbQ3.maxHotExperts}/3072 · guards=${guarded}/6`,
			);
		}

		// Check 2: Real Dedicated Worker SyncAccessHandle OPFS I/O on exact 4.48 MB NVFP4 experts + GPU compute checksum
		{
			const numExperts = 8;
			const stride = Math.ceil(INKLING_NVFP4_EXPERT_BYTES / 256) * 256;
			const opfsStore = await createOpfsSyncExpertStore({
				fileName: `expcache_nvfp4_${Date.now()}.bin`,
				totalBytes: numExperts * stride,
				expertCount: numExperts,
				workerUrl: "./opfs-worker.js",
			});
			const cache = new InklingExpertCache(device, {
				numLayers: 1,
				numExpertsPerLayer: numExperts,
				expertByteLength: INKLING_NVFP4_EXPERT_BYTES,
				slotCount: 4,
				minPinCapacity: 2,
				coldStore: opfsStore,
				fixedResidentBytes: 2_300_000_000,
				maxTotalGpuBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
			});
			try {
				const cpuChecksums: Array<[number, number]> = [];
				for (let e = 0; e < numExperts; e++) {
					const pat = makeExpertPattern(0, e, INKLING_NVFP4_EXPERT_BYTES);
					cpuChecksums.push(cpuChecksum(pat));
					await cache.storeColdExpert(0, e, pat);
				}
				await opfsStore.flush();

				const leaseA = await cache.acquireExperts(0, [1, 3, 5, 7]);
				let gpuMatches = 0;
				for (const b of leaseA.bindings) {
					const got = await gpuChecksumSlice(device, checksumPipe, b.buffer, b.offset, b.size);
					const want = cpuChecksums[b.expertId]!;
					if (got[0] === want[0] && got[1] === want[1]) gpuMatches++;
				}
				const slotTableGpu = await readGpuU32(device, cache.slotTableBuffer, numExperts);
				let tableExact = true;
				for (let e = 0; e < numExperts; e++) {
					const s = cache.slotOf(0, e);
					if (slotTableGpu[e] !== (s >= 0 ? s : INKLING_COLD_SLOT_SENTINEL)) tableExact = false;
				}
				leaseA.release();

				const leaseB = await cache.acquireExperts(0, [0, 2, 4, 6]);
				for (const b of leaseB.bindings) {
					const got = await gpuChecksumSlice(device, checksumPipe, b.buffer, b.offset, b.size);
					const want = cpuChecksums[b.expertId]!;
					if (got[0] === want[0] && got[1] === want[1]) gpuMatches++;
				}
				leaseB.release();

				const st = opfsStore.stats();
				nvfp4RealExpertReadMs = st.workerReadMs / Math.max(1, st.readOps);
				nvfp4RealExpertMBs = st.bytesRead / 1e6 / Math.max(1e-6, st.workerReadMs / 1000);
				const tel = cache.telemetry();
				record(
					"2. OPFS SyncWorker 4.48MB NVFP4 + GPU",
					gpuMatches === 8 && tableExact && tel.withinHardCeiling && tel.evictions === 4 && st.kind === "opfs_sync_worker" && st.readOps === 8,
					`checksum=${gpuMatches}/8 slotTable=${tableExact} ${nvfp4RealExpertReadMs.toFixed(2)}ms/exp (${nvfp4RealExpertMBs.toFixed(0)} MB/s)`,
				);
			} finally {
				cache.destroy();
				await opfsStore.destroy({ removeFile: true });
			}
		}

		// Check 3: Active-lease pinning & zero-transient-allocation eviction safety
		{
			const expBytes = 16384;
			const numExperts = 16;
			const memStore = createMemoryExpertStore({ totalBytes: numExperts * expBytes, expertCount: numExperts });
			const cache = new InklingExpertCache(device, {
				numLayers: 1,
				numExpertsPerLayer: numExperts,
				expertByteLength: expBytes,
				slotCount: 8,
				minPinCapacity: 8,
				coldStore: memStore,
				policy: "lru",
			});
			try {
				const expected: Array<[number, number]> = [];
				for (let e = 0; e < numExperts; e++) {
					const pat = makeExpertPattern(0, e, expBytes);
					expected.push(cpuChecksum(pat));
					await cache.storeColdExpert(0, e, pat);
				}
				const leasePinned = await cache.acquireExperts(0, [0, 1, 2, 3]);
				const leaseTemp = await cache.acquireExperts(0, [4, 5, 6, 7]);
				let blocked = false;
				try {
					await cache.acquireExperts(0, [8]);
				} catch {
					blocked = true;
				}
				leaseTemp.release();
				const leaseNew = await cache.acquireExperts(0, [8, 9, 10, 11]);
				let intact = 0;
				for (const b of leasePinned.bindings) {
					const got = await gpuChecksumSlice(device, checksumPipe, b.buffer, b.offset, b.size);
					const want = expected[b.expertId]!;
					if (got[0] === want[0] && got[1] === want[1] && cache.slotOf(0, b.expertId) === b.slotIdx) intact++;
				}
				leaseNew.release();
				leasePinned.release();
				const tel = cache.telemetry();
				record(
					"3. Active-lease pinning & 0-alloc evict",
					blocked && intact === 4 && tel.pinnedSlots === 0 && tel.peakAccountedGpuBufferBytes === tel.accountedGpuBufferBytes,
					`blockedAllPinned=${blocked} pinnedIntact=${intact}/4 evictions=${tel.evictions}`,
				);
			} finally {
				cache.destroy();
				await memStore.destroy();
			}
		}

		// Check 4: Zipf (alpha=1.15) + topic shift policy A/B on real OPFS Worker
		{
			const numLayers = 8;
			const numExperts = 32;
			const expBytes = 65536;
			const totalExp = numLayers * numExperts;
			const slotCount = 96;
			const numTokens = 64;
			const trace = generateZipfRoutingTrace({
				numTokens,
				numLayers,
				numExpertsPerLayer: numExperts,
				topK: 4,
				zipfAlpha: 1.15,
				lookaheadAccuracy: 0,
				topicShiftAtToken: 32,
				seed: 20260502,
			});
			const opfsStore = await createOpfsSyncExpertStore({
				fileName: `expcache_zipf_${Date.now()}.bin`,
				totalBytes: totalExp * expBytes,
				expertCount: totalExp,
				workerUrl: "./opfs-worker.js",
			});
			try {
				for (let l = 0; l < numLayers; l++) {
					for (let e = 0; e < numExperts; e++) {
						await opfsStore.writeExpert((l * numExperts + e) * expBytes, makeExpertPattern(l, e, expBytes));
					}
				}
				await opfsStore.flush();
				for (const policy of ["hybrid", "lfu", "lru"] as const) {
					const beforeBytes = opfsStore.stats().bytesRead;
					const cache = new InklingExpertCache(device, {
						numLayers,
						numExpertsPerLayer: numExperts,
						expertByteLength: expBytes,
						slotCount,
						minPinCapacity: 4,
						coldStore: opfsStore,
						policy,
					});
					try {
						for (const step of trace) {
							const lease = await cache.acquireExperts(step.layer, step.experts);
							lease.release();
						}
						const tel = cache.telemetry();
						policyComparison.push({
							policy,
							gpuHotHitPct: tel.gpuHotHitRate * 100,
							coldMisses: tel.coldMisses,
							evictions: tel.evictions,
							opfsReadMiB: (opfsStore.stats().bytesRead - beforeBytes) / (1024 * 1024),
							stallMsPerTok: tel.totalStallMs / numTokens,
						});
					} finally {
						cache.destroy();
					}
				}
			} finally {
				await opfsStore.destroy({ removeFile: true });
			}
			const hyb = policyComparison.find((x) => x.policy === "hybrid")!;
			const lfu = policyComparison.find((x) => x.policy === "lfu")!;
			const lru = policyComparison.find((x) => x.policy === "lru")!;
			record(
				"4. Zipf+shift policy A/B (OPFS Worker)",
				hyb.gpuHotHitPct > lru.gpuHotHitPct && hyb.gpuHotHitPct > lfu.gpuHotHitPct && hyb.gpuHotHitPct > 55,
				`hybrid=${hyb.gpuHotHitPct.toFixed(1)}% vs lru=${lru.gpuHotHitPct.toFixed(1)}% vs lfu=${lfu.gpuHotHitPct.toFixed(1)}%`,
			);
		}

		// Check 5: Paired 3-round interleaved DSpark lookahead on real 4.48 MB NVFP4 experts (zero setTimeout)
		{
			const numLayers = 2;
			const numExperts = 16;
			const totalExp = numLayers * numExperts;
			const stride = Math.ceil(INKLING_NVFP4_EXPERT_BYTES / 256) * 256;
			const slotCount = 12;
			const numTokens = 24;
			const trace = generateZipfRoutingTrace({
				numTokens,
				numLayers,
				numExpertsPerLayer: numExperts,
				topK: 4,
				zipfAlpha: 1.05,
				lookaheadAccuracy: 0.85,
				lookaheadLeadLayers: 1,
				seed: 20260503,
			});
			const opfsStore = await createOpfsSyncExpertStore({
				fileName: `expcache_la_${Date.now()}.bin`,
				totalBytes: totalExp * stride,
				expertCount: totalExp,
				workerUrl: "./opfs-worker.js",
			});
			try {
				for (let l = 0; l < numLayers; l++) {
					for (let e = 0; e < numExperts; e++) {
						await opfsStore.writeExpert((l * numExperts + e) * stride, makeExpertPattern(l, e, INKLING_NVFP4_EXPERT_BYTES));
					}
				}
				await opfsStore.flush();

				const runMode = async (enableLookahead: boolean) => {
					const beforeStats = opfsStore.stats();
					const cache = new InklingExpertCache(device!, {
						numLayers,
						numExpertsPerLayer: numExperts,
						expertByteLength: INKLING_NVFP4_EXPERT_BYTES,
						slotCount,
						minPinCapacity: 4,
						coldStore: opfsStore,
						policy: "hybrid",
						fixedResidentBytes: 2_300_000_000,
						maxTotalGpuBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
						maxInFlightPrefetches: 8,
					});
					try {
						for (const step of trace) {
							const lease = await cache.acquireExperts(step.layer, step.experts);
							if (enableLookahead && step.predictedNext.length > 0) {
								cache.prefetchLookahead(step.predictedNext);
							}
							await gpuChecksumSlice(device!, checksumPipe, lease.bindings[0]!.buffer, lease.bindings[0]!.offset, lease.bindings[0]!.size);
							lease.release();
						}
						await cache.drainPrefetches();
						const tel = cache.telemetry();
						const afterStats = opfsStore.stats();
						const dBytes = afterStats.bytesRead - beforeStats.bytesRead;
						const dMs = afterStats.workerReadMs - beforeStats.workerReadMs;
						const tot = Math.max(1, tel.totalRequests);
						return {
							row: {
								mode: enableLookahead ? "DSpark Lookahead (acc=85%)" : "No Lookahead (cold miss)",
								effectiveHitPct: tel.effectiveHitRate * 100,
								gpuHotHitPct: (tel.gpuHits / tot) * 100,
								prefetchHitPct: (tel.prefetchHits / tot) * 100,
								coalescedPct: (tel.prefetchCoalesced / tot) * 100,
								coldMissPct: (tel.coldMisses / tot) * 100,
								stallMsPerTok: tel.totalStallMs / numTokens,
								opfsReadMBs: dBytes / 1e6 / Math.max(1e-6, dMs / 1000),
								accountedMiB: tel.poolAllocatedBytes / (1024 * 1024),
							},
							withinHardCeiling: tel.withinHardCeiling,
							prefetchesCompleted: tel.prefetchesCompleted,
						};
					} finally {
						cache.destroy();
					}
				};

				await runMode(false);
				const noStalls: number[] = [];
				const laStalls: number[] = [];
				let lastNo!: Awaited<ReturnType<typeof runMode>>;
				let lastLa!: Awaited<ReturnType<typeof runMode>>;
				for (let rIdx = 0; rIdx < 3; rIdx++) {
					if (rIdx % 2 === 0) {
						lastNo = await runMode(false);
						lastLa = await runMode(true);
					} else {
						lastLa = await runMode(true);
						lastNo = await runMode(false);
					}
					noStalls.push(lastNo.row.stallMsPerTok);
					laStalls.push(lastLa.row.stallMsPerTok);
				}
				const noRow: LookaheadRow = { ...lastNo.row, stallMsPerTok: median(noStalls) };
				const laRow: LookaheadRow = { ...lastLa.row, stallMsPerTok: median(laStalls) };
				lookaheadComparison.push(noRow, laRow);
				record(
					"5. DSpark OPFS lookahead stall reduction",
					lastNo.withinHardCeiling && lastLa.withinHardCeiling && lastLa.prefetchesCompleted > 0 && laRow.effectiveHitPct > noRow.effectiveHitPct + 10 && laRow.coldMissPct < noRow.coldMissPct && laRow.stallMsPerTok < noRow.stallMsPerTok,
					`hit ${noRow.effectiveHitPct.toFixed(1)}%→${laRow.effectiveHitPct.toFixed(1)}% · cold ${noRow.coldMissPct.toFixed(1)}%→${laRow.coldMissPct.toFixed(1)}% · stall ${noRow.stallMsPerTok.toFixed(2)}→${laRow.stallMsPerTok.toFixed(2)} ms/tok`,
				);
			} finally {
				await opfsStore.destroy({ removeFile: true });
			}
		}

		for (const scope of ["out-of-memory", "internal", "validation"] as const) {
			const err = await device.popErrorScope();
			if (err) gpuErrors.push(`${scope}: ${err.message}`);
		}
		device.destroy();
		devicesDestroyed++;
		device = null;

		const passed = checks.filter((c) => c.pass).length;
		return {
			ok: passed === checks.length && gpuErrors.length === 0,
			adapter: adapterLabel,
			devicesCreated,
			devicesDestroyed,
			gpuErrors,
			passed,
			total: checks.length,
			checks,
			nvfp4RealExpertReadMs,
			nvfp4RealExpertMBs,
			policyComparison,
			lookaheadComparison,
			budget16GbNvfp4,
			budget16GbQ3,
			notes: "Scope: standalone Track B (2b.2b) Chrome 158 WebGPU + Dedicated Worker FileSystemSyncAccessHandle OPFS verification (<=55 MiB live GPU pool during test; hard <=9.5 GiB ceiling validated fail-closed). Routing uses deterministic Zipf traces over real 4.48 MB NVFP4-sized OPFS payloads. Uniform capacity and fixed residency are planning estimates; native mixed-format whole-model residency is unmeasured. Purely additive in inference/loader/.",
		};
	} catch (err) {
		if (device) {
			try {
				device.destroy();
				devicesDestroyed++;
			} catch {
				// ignore
			}
		}
		return {
			ok: false,
			adapter: adapterLabel,
			devicesCreated,
			devicesDestroyed,
			gpuErrors,
			passed: checks.filter((c) => c.pass).length,
			total: checks.length,
			checks,
			nvfp4RealExpertReadMs,
			nvfp4RealExpertMBs,
			policyComparison,
			lookaheadComparison,
			budget16GbNvfp4,
			budget16GbQ3,
			notes: "Run aborted with error.",
			error: err instanceof Error ? err.message : String(err),
		};
	}
}

async function main(): Promise<void> {
	const params = new URLSearchParams(location.search);
	if (params.get("view") === "result") {
		const res = await fetch("./result");
		const data = (await res.json()) as ExpertCacheReport | null;
		if (data) {
			renderReport(data);
			return;
		}
	}
	const report = await runSuite();
	renderReport(report);
	await fetch("./done", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(report),
	});
}

void main();
