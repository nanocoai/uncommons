/**
 * Track 6e: GPU-Guarded Indirect Continuation & In-Place Slot Resolver for Bounded Expert Caches.
 *
 * Eliminates unnecessary mid-token GPU->CPU submit/mapAsync round trips when routed experts hit a
 * bounded VRAM expert cache (12 syncs/token under `loop-resident`, up to 48 under `uniform`):
 *
 *   1. A compact GPU `SlotMap[numLayers, expertsPerLayer]` (12 KiB for 24x128) holds each expert's
 *      resident physical slot index or `BOUNDED_GATE_MISS` (`0xffffffff`).
 *   2. Right after a capped layer's router TopK writes logical IDs to `RouterIds[0..topK-1]`, one
 *      32-thread `BOUNDED_EXPERT_GATE_WGSL` dispatch checks all `topK` slots on the GPU:
 *        - All hit (and not previously halted): rewrites `RouterIds[0..topK-1]` to physical slots
 *          in place, logs the logical IDs into `HitLog[visitIdx]` for exact CPU LRU replay, and
 *          copies the next segment's pre-deduplicated `(wgX, wgY, wgZ)` indirect tuples from
 *          `TemplateIndirect` into `ActiveIndirect`.
 *        - Any miss (first miss in submission): records `halted = 1`, `missVisit`, `missLayer`, and
 *          the untouched logical `missExperts[0..topK-1]` into `GateState`, leaving downstream
 *          `ActiveIndirect` slots at `(0, 0, 0)` (WebGPU zero-workgroup no-op -> zero wasted compute
 *          and zero mutated KV/SConv/residual state).
 *   3. One single `mapAsync` reads `GateState + HitLog (+ optional nextToken)` at submission end:
 *        - `halted == false`: entire token finished in 1 submission (0 mid-token round trips).
 *        - `halted == true`: CPU replays `hits` in ascending visit order for bit-exact LRU state,
 *          fetches only `missLayer`'s cold experts, syncs that layer's 512-byte `SlotMap` row, and
 *          resumes at `(startVisit = missVisit, startAtMoe = true)`.
 *
 * Pure portable WGSL (`@workgroup_size(64)` / `@workgroup_size(32)`): zero subgroup requirements,
 * statically uniform barriers, and zero per-token GPU buffer or bind-group allocations.
 */

export const BOUNDED_GATE_MISS = 0xffffffff;
export const BOUNDED_GATE_MAX_TOPK = 16;
export const BOUNDED_GATE_MAX_VISITS = 64;
export const BOUNDED_GATE_STATE_U32S = 24;
export const BOUNDED_GATE_STATE_BYTES = BOUNDED_GATE_STATE_U32S * 4;
export const BOUNDED_GATE_DEFAULT_MAX_INDIRECT_SLOTS = 1024;

/** 16-byte uniform for `BOUNDED_GATE_INIT_WGSL`. */
export const BOUNDED_GATE_INIT_PARAMS_BYTES = 16;
/** 32-byte uniform for `BOUNDED_EXPERT_GATE_WGSL`. */
export const BOUNDED_GATE_PARAMS_BYTES = 32;

/**
 * Single-workgroup initializer run once at the start of a gated submission.
 * Clears `GateState` (`halted=0`, `missVisit=missLayer=0xffffffff`, masks/experts=0)
 * and zeroes `ActiveIndirect[0 .. totalIndirectU32s - 1]`.
 */
export const BOUNDED_GATE_INIT_WGSL = /* wgsl */ `
struct InitParams {
	totalIndirectU32s: u32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: InitParams;
@group(0) @binding(1) var<storage, read_write> GateState: array<u32>;
@group(0) @binding(2) var<storage, read_write> ActiveIndirect: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	if (tid < 24u) {
		var v = 0u;
		if (tid == 1u || tid == 2u) {
			v = 0xffffffffu;
		}
		GateState[tid] = v;
	}
	for (var i = tid; i < p.totalIndirectU32s; i = i + 64u) {
		ActiveIndirect[i] = 0u;
	}
}`;

/**
 * Track 6v: Single-workgroup chained initializer for 2-deep pipelined bounded decode.
 * Reads the previous in-flight submission's `PrevGateState[0]`:
 *   - If `0` (previous token hit all gates): initializes `GateState[0] = 0` and copies the pre-gate
 *     segment `TemplateIndirect[0 .. preSegU32s - 1]` into `ActiveIndirect` so embed, attention,
 *     short-conv, KV write, and first router execute immediately without a CPU bubble.
 *   - If `!= 0` (previous token halted on a miss or carried over a halt): sets `GateState[0] = 2`
 *     (`carriedOver`) and leaves every `ActiveIndirect` slot at `(0, 0, 0)` so EVERY dispatch of
 *     this submission (including embed and layer-0 conv/KV) executes as a zero-workgroup no-op.
 */
export const BOUNDED_GATE_CHAIN_INIT_WGSL = /* wgsl */ `
struct ChainInitParams {
	totalIndirectU32s: u32,
	preSegU32s: u32,
	_p0: u32,
	_p1: u32,
}
@group(0) @binding(0) var<uniform> p: ChainInitParams;
@group(0) @binding(1) var<storage, read> PrevGateState: array<u32>;
@group(0) @binding(2) var<storage, read_write> GateState: array<u32>;
@group(0) @binding(3) var<storage, read> TemplateIndirect: array<u32>;
@group(0) @binding(4) var<storage, read_write> ActiveIndirect: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	let prevHalted = PrevGateState[0];
	if (tid < 24u) {
		var v = 0u;
		if (tid == 0u) {
			v = select(0u, 2u, prevHalted != 0u);
		} else if (tid == 1u || tid == 2u) {
			v = 0xffffffffu;
		}
		GateState[tid] = v;
	}
	for (var i = tid; i < p.totalIndirectU32s; i = i + 64u) {
		if (prevHalted == 0u && i < p.preSegU32s) {
			ActiveIndirect[i] = TemplateIndirect[i];
		} else {
			ActiveIndirect[i] = 0u;
		}
	}
}`;

/**
 * Single-workgroup expert cache gate + in-place slot resolver + segment activator.
 * All 32 threads execute every `workgroupBarrier()` unconditionally for strict WGSL uniformity.
 * Duplicate logical IDs and out-of-range logical IDs (`>= expertsPerLayer`) are handled safely.
 */
export const BOUNDED_EXPERT_GATE_WGSL = /* wgsl */ `
struct GateParams {
	visitIdx: u32,
	layerIdx: u32,
	expertsPerLayer: u32,
	topK: u32,
	segStartSlot: u32,
	segSlotCount: u32,
	_p0: u32,
	_p1: u32,
}
@group(0) @binding(0) var<uniform> p: GateParams;
@group(0) @binding(1) var<storage, read> SlotMap: array<u32>;
@group(0) @binding(2) var<storage, read_write> RouterIds: array<u32>;
@group(0) @binding(3) var<storage, read_write> GateState: array<u32>;
@group(0) @binding(4) var<storage, read_write> HitLog: array<u32>;
@group(0) @binding(5) var<storage, read> TemplateIndirect: array<u32>;
@group(0) @binding(6) var<storage, read_write> ActiveIndirect: array<u32>;

var<workgroup> shHalted: u32;
var<workgroup> shMiss: u32;
var<workgroup> shLogical: array<u32, 16>;
var<workgroup> shSlot: array<u32, 16>;

@compute @workgroup_size(32)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	if (tid == 0u) {
		shHalted = GateState[0];
		shMiss = 0u;
	}
	workgroupBarrier();

	if (shHalted == 0u && tid < p.topK) {
		let logical = RouterIds[tid];
		shLogical[tid] = logical;
		var slot = 0xffffffffu;
		if (logical < p.expertsPerLayer) {
			slot = SlotMap[p.layerIdx * p.expertsPerLayer + logical];
		}
		shSlot[tid] = slot;
	}
	workgroupBarrier();

	if (shHalted == 0u && tid == 0u) {
		var anyMiss = 0u;
		for (var k = 0u; k < p.topK; k = k + 1u) {
			if (shSlot[k] == 0xffffffffu) {
				anyMiss = 1u;
				break;
			}
		}
		shMiss = anyMiss;
		if (anyMiss != 0u) {
			GateState[0] = 1u;
			GateState[1] = p.visitIdx;
			GateState[2] = p.layerIdx;
			for (var k = 0u; k < p.topK; k = k + 1u) {
				GateState[8u + k] = shLogical[k];
			}
		} else {
			if (p.visitIdx < 32u) {
				GateState[3] = GateState[3] | (1u << p.visitIdx);
			} else if (p.visitIdx < 64u) {
				GateState[4] = GateState[4] | (1u << (p.visitIdx - 32u));
			}
			GateState[5] = GateState[5] + 1u;
		}
	}
	workgroupBarrier();

	if (shHalted == 0u && shMiss == 0u) {
		if (tid < p.topK) {
			RouterIds[tid] = shSlot[tid];
			HitLog[p.visitIdx * p.topK + tid] = shLogical[tid];
		}
		let totalU32s = p.segSlotCount * 3u;
		let baseU32 = p.segStartSlot * 3u;
		for (var i = tid; i < totalU32s; i = i + 32u) {
			ActiveIndirect[baseU32 + i] = TemplateIndirect[baseU32 + i];
		}
	}
}`;

export interface BoundedIndirectGateOptions {
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	readonly topK: number;
	readonly numVisits: number;
	readonly routerIdsBuf: GPUBuffer;
	/** Optional shared `SlotMap` GPU buffer (for ping-pong pipelined gates sharing one slot table; not destroyed by this gate). */
	readonly sharedSlotMapBuf?: GPUBuffer;
	/** Max distinct `(segment, wgX, wgY, wgZ)` indirect slots per submission (default 1024). */
	readonly maxIndirectSlots?: number;
}

export interface BoundedGateHitRecord {
	readonly visitIdx: number;
	readonly expertIds: Uint32Array;
}

export interface BoundedGateReadback {
	readonly halted: boolean;
	/** True when this chained submission was skipped as a 0-workgroup no-op because its predecessor halted. */
	readonly carriedOver: boolean;
	readonly missVisit: number;
	readonly missLayer: number;
	readonly missExperts: Uint32Array;
	readonly hitGateCount: number;
	/** Ascending visit order of every gated visit that hit in this submission. */
	readonly hits: readonly BoundedGateHitRecord[];
	/** Extra u32 copied into the tail of `readbackBuf` (e.g., `argmaxTokenBuf`), or 0 if omitted. */
	readonly extraToken: number;
}

interface RecordedGate {
	readonly visitIdx: number;
	readonly layerIdx: number;
	readonly segStartSlot: number;
	segSlotCount: number;
}

/**
 * Pure CPU segment indirect-dispatch deduplicator.
 * Within each gated segment, identical `(x, y, z)` dispatch counts share a single 12-byte slot
 * in `TemplateIndirect` / `ActiveIndirect`, keeping total VRAM and gate copy work tiny.
 */
export class SegmentIndirectRecorder {
	readonly maxSlots: number;
	readonly maxGates: number;
	readonly templateU32: Uint32Array;
	private _usedSlots = 0;
	private _preSegSlots = 0;
	private readonly _gates: RecordedGate[] = [];
	private readonly segMap = new Map<number | string, number>();
	private gated = false;

	constructor(maxSlots: number, maxGates: number) {
		if (!Number.isInteger(maxSlots) || maxSlots < 1) throw new RangeError(`maxSlots (${maxSlots}) must be >= 1`);
		if (!Number.isInteger(maxGates) || maxGates < 1) throw new RangeError(`maxGates (${maxGates}) must be >= 1`);
		this.maxSlots = maxSlots;
		this.maxGates = maxGates;
		this.templateU32 = new Uint32Array(maxSlots * 3);
	}

	reset(startGated = false): void {
		this._usedSlots = 0;
		this._preSegSlots = 0;
		this._gates.length = 0;
		this.gated = startGated;
		this.segMap.clear();
	}

	get usedSlots(): number {
		return this._usedSlots;
	}

	/** Number of deduplicated indirect slots in the initial pre-gate segment (`> 0` only on chained submissions). */
	get preSegSlots(): number {
		return this._preSegSlots;
	}

	get gates(): readonly RecordedGate[] {
		return this._gates;
	}

	get isGated(): boolean {
		return this.gated;
	}

	/**
	 * Open a new gated segment controlled by `(visitIdx, layerIdx)`.
	 * Returns the gate index (`0 .. maxGates - 1`) whose pre-baked bind group should be dispatched.
	 */
	openGate(visitIdx: number, layerIdx: number): number {
		const idx = this._gates.length;
		if (idx >= this.maxGates) {
			throw new RangeError(`SegmentIndirectRecorder exceeded maxGates (${this.maxGates})`);
		}
		this._gates.push({
			visitIdx,
			layerIdx,
			segStartSlot: this._usedSlots,
			segSlotCount: 0,
		});
		this.segMap.clear();
		this.gated = true;
		return idx;
	}

	/**
	 * Allocate (or reuse within the current segment) a 12-byte indirect slot for `(x, y, z)`.
	 * Returns the byte offset into `activeIndirectBuf`, or `-1` when still in unconditional segment 0.
	 */
	allocDispatchOffset(x: number, y = 1, z = 1): number {
		if (!Number.isSafeInteger(x) || x < 0 || x > 65535) {
			throw new RangeError(`allocDispatchOffset x (${x}) must be an integer in 0..65535`);
		}
		if (!Number.isSafeInteger(y) || y < 0 || y > 65535) {
			throw new RangeError(`allocDispatchOffset y (${y}) must be an integer in 0..65535`);
		}
		if (!Number.isSafeInteger(z) || z < 0 || z > 65535) {
			throw new RangeError(`allocDispatchOffset z (${z}) must be an integer in 0..65535`);
		}
		if (!this.gated) return -1;
		const map = this.segMap;
		const ux = x >>> 0;
		const uy = y >>> 0;
		const uz = z >>> 0;
		const key: number | string =
			ux <= 0xffff && uy <= 0xffff && uz <= 0xffff ? ux * 4294967296 + uy * 65536 + uz : `${ux},${uy},${uz}`;
		const existing = map.get(key);
		if (existing !== undefined) return existing * 12;
		if (this._usedSlots >= this.maxSlots) {
			throw new RangeError(`SegmentIndirectRecorder exceeded maxSlots (${this.maxSlots})`);
		}
		const slot = this._usedSlots++;
		const off = slot * 3;
		this.templateU32[off] = ux;
		this.templateU32[off + 1] = uy;
		this.templateU32[off + 2] = uz;
		map.set(key, slot);
		if (this._gates.length === 0) {
			this._preSegSlots++;
		} else {
			this._gates[this._gates.length - 1]!.segSlotCount++;
		}
		return slot * 12;
	}
}

/**
 * Parse the staging readback buffer produced by `BoundedIndirectGate.encodeReadback`.
 * Pure function (usable for both GPU readbacks and offline unit verification).
 */
export function parseBoundedGateReadback(
	raw: Uint32Array,
	numVisits: number,
	topK: number,
): BoundedGateReadback {
	if (!Number.isInteger(numVisits) || numVisits < 1 || numVisits > BOUNDED_GATE_MAX_VISITS) {
		throw new RangeError(`parseBoundedGateReadback: numVisits (${numVisits}) must be in 1..${BOUNDED_GATE_MAX_VISITS}`);
	}
	if (!Number.isInteger(topK) || topK < 1 || topK > BOUNDED_GATE_MAX_TOPK) {
		throw new RangeError(`parseBoundedGateReadback: topK (${topK}) must be in 1..${BOUNDED_GATE_MAX_TOPK}`);
	}
	const minU32s = BOUNDED_GATE_STATE_U32S + numVisits * topK + 1;
	if (raw.length < minU32s) {
		throw new RangeError(`parseBoundedGateReadback: buffer too small (${raw.length} < ${minU32s} u32s)`);
	}
	const stateFlag = raw[0]!;
	const halted = stateFlag !== 0;
	const carriedOver = stateFlag === 2;
	const ownMiss = halted && !carriedOver;
	const missVisit = ownMiss ? raw[1]! : -1;
	const missLayer = ownMiss ? raw[2]! : -1;
	const hitMaskLo = raw[3]!;
	const hitMaskHi = raw[4]!;
	const hitGateCount = raw[5]!;
	const missExperts = ownMiss ? raw.slice(8, 8 + topK) : new Uint32Array(0);
	const hitLogBase = BOUNDED_GATE_STATE_U32S;
	const hits: BoundedGateHitRecord[] = [];
	for (let v = 0; v < numVisits; v++) {
		const isHit = v < 32 ? ((hitMaskLo >>> v) & 1) !== 0 : ((hitMaskHi >>> (v - 32)) & 1) !== 0;
		if (isHit) {
			const start = hitLogBase + v * topK;
			hits.push({ visitIdx: v, expertIds: raw.slice(start, start + topK) });
		}
	}
	const extraToken = raw[BOUNDED_GATE_STATE_U32S + numVisits * topK]!;
	return { halted, carriedOver, missVisit, missLayer, missExperts, hitGateCount, hits, extraToken };
}

/**
 * Exact CPU reference simulator matching `BOUNDED_EXPERT_GATE_WGSL` semantics across a sequence of
 * gated visits for deterministic parity verification.
 */
export function simulateBoundedGateChain(params: {
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	readonly topK: number;
	readonly slotMap: Uint32Array;
	readonly visits: readonly { readonly visitIdx: number; readonly layerIdx: number; readonly routerIds: readonly number[] }[];
}): {
	readonly halted: boolean;
	readonly missVisit: number;
	readonly missLayer: number;
	readonly missExperts: Uint32Array;
	readonly hitGateCount: number;
	readonly hits: readonly BoundedGateHitRecord[];
	readonly resolvedSlotsByVisit: ReadonlyMap<number, Uint32Array>;
} {
	const { numLayers, expertsPerLayer, topK, slotMap, visits } = params;
	if (!Number.isInteger(numLayers) || numLayers < 1) {
		throw new RangeError(`simulateBoundedGateChain: numLayers (${numLayers}) must be >= 1`);
	}
	if (!Number.isInteger(expertsPerLayer) || expertsPerLayer < 1) {
		throw new RangeError(`simulateBoundedGateChain: expertsPerLayer (${expertsPerLayer}) must be >= 1`);
	}
	if (!Number.isInteger(topK) || topK < 1 || topK > BOUNDED_GATE_MAX_TOPK) {
		throw new RangeError(`simulateBoundedGateChain: topK (${topK}) must be in 1..${BOUNDED_GATE_MAX_TOPK}`);
	}
	const requiredSlotMapLen = numLayers * expertsPerLayer;
	if (slotMap.length < requiredSlotMapLen) {
		throw new RangeError(`simulateBoundedGateChain: slotMap too small (${slotMap.length} < ${requiredSlotMapLen})`);
	}
	const hits: BoundedGateHitRecord[] = [];
	const resolvedSlotsByVisit = new Map<number, Uint32Array>();
	for (const v of visits) {
		if (!Number.isInteger(v.layerIdx) || v.layerIdx < 0 || v.layerIdx >= numLayers) {
			throw new RangeError(`simulateBoundedGateChain: layerIdx (${v.layerIdx}) out of bounds [0, ${numLayers})`);
		}
		if (v.routerIds.length < topK) {
			throw new RangeError(`simulateBoundedGateChain: routerIds length (${v.routerIds.length}) < topK (${topK})`);
		}
		const logical = new Uint32Array(topK);
		const slots = new Uint32Array(topK);
		let anyMiss = false;
		for (let k = 0; k < topK; k++) {
			const e = v.routerIds[k]! >>> 0;
			logical[k] = e;
			const s = e < expertsPerLayer ? slotMap[v.layerIdx * expertsPerLayer + e]! : BOUNDED_GATE_MISS;
			slots[k] = s;
			if (s === BOUNDED_GATE_MISS) anyMiss = true;
		}
		if (anyMiss) {
			return {
				halted: true,
				missVisit: v.visitIdx,
				missLayer: v.layerIdx,
				missExperts: logical,
				hitGateCount: hits.length,
				hits,
				resolvedSlotsByVisit,
			};
		}
		hits.push({ visitIdx: v.visitIdx, expertIds: logical });
		resolvedSlotsByVisit.set(v.visitIdx, slots);
	}
	return {
		halted: false,
		missVisit: -1,
		missLayer: -1,
		missExperts: new Uint32Array(0),
		hitGateCount: hits.length,
		hits,
		resolvedSlotsByVisit,
	};
}

/**
 * Owns all GPU buffers, pre-compiled portable pipelines, and pre-baked bind groups for
 * GPU-guarded indirect continuation during bounded-expert decode. Zero per-token allocations.
 */
export class BoundedIndirectGate {
	readonly device: GPUDevice;
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	readonly topK: number;
	readonly numVisits: number;
	readonly maxIndirectSlots: number;
	readonly uAlign: number;
	readonly recorder: SegmentIndirectRecorder;

	readonly initPipe: GPUComputePipeline;
	readonly chainInitPipe: GPUComputePipeline;
	readonly gatePipe: GPUComputePipeline;

	readonly slotMapBuf: GPUBuffer;
	readonly gateStateBuf: GPUBuffer;
	readonly hitLogBuf: GPUBuffer;
	readonly templateIndirectBuf: GPUBuffer;
	readonly activeIndirectBuf: GPUBuffer;
	readonly initParamsBuf: GPUBuffer;
	readonly gateParamsBuf: GPUBuffer;
	readonly readbackBuf: GPUBuffer;

	private readonly initBg: GPUBindGroup;
	private cachedChainPrev: BoundedIndirectGate | null = null;
	private cachedChainBg: GPUBindGroup | null = null;
	private readonly gateBgs: readonly GPUBindGroup[];
	private readonly slotMapShadow: Uint32Array;
	private readonly layerRowScratch: Uint32Array;
	private readonly initParamsStage: Uint32Array;
	private readonly gateParamsStage: Uint32Array;
	private readonly uploadedTemplateU32: Uint32Array;
	private readonly uploadedGateMeta: Uint32Array;
	private uploadedInitUsedSlots = -1;
	private uploadedInitPreSegSlots = -1;
	private uploadedTemplateLen = -1;
	private uploadedGateCount = -1;
	private _lastFlushWrites = 0;
	private _totalFlushWrites = 0;
	private readonly readbackU32Count: number;
	private readonly ownedBuffers: GPUBuffer[];
	private destroyed = false;

	constructor(device: GPUDevice, opts: BoundedIndirectGateOptions) {
		const { numLayers, expertsPerLayer, topK, numVisits, routerIdsBuf } = opts;
		if (!Number.isInteger(numLayers) || numLayers < 1) throw new RangeError(`numLayers (${numLayers}) must be >= 1`);
		if (!Number.isInteger(expertsPerLayer) || expertsPerLayer < 1) throw new RangeError(`expertsPerLayer (${expertsPerLayer}) must be >= 1`);
		if (!Number.isInteger(topK) || topK < 1 || topK > BOUNDED_GATE_MAX_TOPK) {
			throw new RangeError(`topK (${topK}) must be in 1..${BOUNDED_GATE_MAX_TOPK}`);
		}
		if (!Number.isInteger(numVisits) || numVisits < 1 || numVisits > BOUNDED_GATE_MAX_VISITS) {
			throw new RangeError(`numVisits (${numVisits}) must be in 1..${BOUNDED_GATE_MAX_VISITS}`);
		}
		const maxIndirectSlots = opts.maxIndirectSlots ?? BOUNDED_GATE_DEFAULT_MAX_INDIRECT_SLOTS;
		if (!Number.isInteger(maxIndirectSlots) || maxIndirectSlots < 1) {
			throw new RangeError(`maxIndirectSlots (${maxIndirectSlots}) must be >= 1`);
		}
		const requiredRouterBytes = topK * 4;
		if (routerIdsBuf.size < requiredRouterBytes) {
			throw new RangeError(`routerIdsBuf (${routerIdsBuf.size} B) < required ${requiredRouterBytes} B`);
		}

		this.device = device;
		this.numLayers = numLayers;
		this.expertsPerLayer = expertsPerLayer;
		this.topK = topK;
		this.numVisits = numVisits;
		this.maxIndirectSlots = maxIndirectSlots;
		this.uAlign = Math.max(BOUNDED_GATE_PARAMS_BYTES, device.limits.minUniformBufferOffsetAlignment || 256);
		this.recorder = new SegmentIndirectRecorder(maxIndirectSlots, numVisits);

		this.initPipe = device.createComputePipeline({
			label: "bounded_gate_init",
			layout: "auto",
			compute: { module: device.createShaderModule({ label: "bounded_gate_init", code: BOUNDED_GATE_INIT_WGSL }), entryPoint: "main" },
		});
		this.chainInitPipe = device.createComputePipeline({
			label: "bounded_gate_chain_init",
			layout: "auto",
			compute: { module: device.createShaderModule({ label: "bounded_gate_chain_init", code: BOUNDED_GATE_CHAIN_INIT_WGSL }), entryPoint: "main" },
		});
		this.gatePipe = device.createComputePipeline({
			label: "bounded_expert_gate",
			layout: "auto",
			compute: { module: device.createShaderModule({ label: "bounded_expert_gate", code: BOUNDED_EXPERT_GATE_WGSL }), entryPoint: "main" },
		});

		const owned: GPUBuffer[] = [];
		const mkBuf = (label: string, size: number, usage: GPUBufferUsageFlags) => {
			const b = device.createBuffer({ label, size: Math.max(4, size), usage });
			owned.push(b);
			return b;
		};

		const hitLogBytes = numVisits * topK * 4;
		const indirectBytes = maxIndirectSlots * 12;
		this.readbackU32Count = BOUNDED_GATE_STATE_U32S + numVisits * topK + 1;

		const slotMapBytes = numLayers * expertsPerLayer * 4;
		try {
			if (opts.sharedSlotMapBuf) {
				if (opts.sharedSlotMapBuf.size < slotMapBytes) {
					throw new RangeError(`sharedSlotMapBuf (${opts.sharedSlotMapBuf.size} B) < required ${slotMapBytes} B`);
				}
				this.slotMapBuf = opts.sharedSlotMapBuf;
			} else {
				this.slotMapBuf = mkBuf("bounded_gate_slot_map", slotMapBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			}
			this.gateStateBuf = mkBuf("bounded_gate_state", BOUNDED_GATE_STATE_BYTES, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
			this.hitLogBuf = mkBuf("bounded_gate_hit_log", hitLogBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
			this.templateIndirectBuf = mkBuf("bounded_gate_template_ind", indirectBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			this.activeIndirectBuf = mkBuf(
				"bounded_gate_active_ind",
				indirectBytes,
				GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
			);
			this.initParamsBuf = mkBuf("bounded_gate_init_u", BOUNDED_GATE_INIT_PARAMS_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
			this.gateParamsBuf = mkBuf("bounded_gate_params_u", numVisits * this.uAlign, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
			this.readbackBuf = mkBuf("bounded_gate_readback", this.readbackU32Count * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
			this.ownedBuffers = owned;

			this.slotMapShadow = new Uint32Array(numLayers * expertsPerLayer).fill(BOUNDED_GATE_MISS);
			this.layerRowScratch = new Uint32Array(expertsPerLayer);
			this.initParamsStage = new Uint32Array(4);
			this.gateParamsStage = new Uint32Array((numVisits * this.uAlign) >>> 2);
			this.uploadedTemplateU32 = new Uint32Array(maxIndirectSlots * 3);
			this.uploadedGateMeta = new Uint32Array(numVisits * 4);

			this.initBg = device.createBindGroup({
				layout: this.initPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: this.initParamsBuf } },
					{ binding: 1, resource: { buffer: this.gateStateBuf } },
					{ binding: 2, resource: { buffer: this.activeIndirectBuf } },
				],
			});

			const gateLayout = this.gatePipe.getBindGroupLayout(0);
			const gateBgs: GPUBindGroup[] = [];
			for (let g = 0; g < numVisits; g++) {
				gateBgs.push(
					device.createBindGroup({
						layout: gateLayout,
						entries: [
							{ binding: 0, resource: { buffer: this.gateParamsBuf, offset: g * this.uAlign, size: BOUNDED_GATE_PARAMS_BYTES } },
							{ binding: 1, resource: { buffer: this.slotMapBuf } },
							{ binding: 2, resource: { buffer: routerIdsBuf } },
							{ binding: 3, resource: { buffer: this.gateStateBuf } },
							{ binding: 4, resource: { buffer: this.hitLogBuf } },
							{ binding: 5, resource: { buffer: this.templateIndirectBuf } },
							{ binding: 6, resource: { buffer: this.activeIndirectBuf } },
						],
					}),
				);
			}
			this.gateBgs = gateBgs;
		} catch (err) {
			for (const b of owned) b.destroy();
			throw err;
		}
	}

	/** Total GPU VRAM owned by this gate (bytes). */
	get vramBytes(): number {
		let sum = 0;
		for (const b of this.ownedBuffers) sum += b.size;
		return sum;
	}

	/** Number of `queue.writeBuffer` calls issued by the most recent `flushUploads()` (0 on unchanged steady-state tokens). */
	get lastFlushWrites(): number {
		return this._lastFlushWrites;
	}

	/** Cumulative `queue.writeBuffer` calls issued by `flushUploads()` across this gate's lifetime. */
	get totalFlushWrites(): number {
		return this._totalFlushWrites;
	}

	/** Synchronize a single layer's `slotMap` row (`expertsPerLayer * 4` bytes) directly via a row writer. */
	syncLayerFrom(layerIdx: number, fillRow: (row: Uint32Array) => void): void {
		this.assertAlive();
		if (!Number.isInteger(layerIdx) || layerIdx < 0 || layerIdx >= this.numLayers) {
			throw new RangeError(`layerIdx (${layerIdx}) out of bounds [0, ${this.numLayers})`);
		}
		const base = layerIdx * this.expertsPerLayer;
		this.layerRowScratch.set(this.slotMapShadow.subarray(base, base + this.expertsPerLayer));
		fillRow(this.layerRowScratch);
		this.slotMapShadow.set(this.layerRowScratch, base);
		this.device.queue.writeBuffer(
			this.slotMapBuf,
			base * 4,
			this.slotMapShadow.buffer as ArrayBuffer,
			base * 4,
			this.expertsPerLayer * 4,
		);
	}

	/** Synchronize a single layer's `slotMap` row (`expertsPerLayer * 4` bytes) to the GPU. */
	syncLayerSlots(layerIdx: number, slotOf: (expertId: number) => number): void {
		this.assertAlive();
		if (!Number.isInteger(layerIdx) || layerIdx < 0 || layerIdx >= this.numLayers) {
			throw new RangeError(`layerIdx (${layerIdx}) out of bounds [0, ${this.numLayers})`);
		}
		const base = layerIdx * this.expertsPerLayer;
		for (let e = 0; e < this.expertsPerLayer; e++) {
			const s = slotOf(e);
			this.slotMapShadow[base + e] = Number.isInteger(s) && s >= 0 && s < BOUNDED_GATE_MISS ? s >>> 0 : BOUNDED_GATE_MISS;
		}
		this.device.queue.writeBuffer(
			this.slotMapBuf,
			base * 4,
			this.slotMapShadow.buffer as ArrayBuffer,
			base * 4,
			this.expertsPerLayer * 4,
		);
	}

	/** Synchronize all layers' `slotMap` entries to the GPU in one write. */
	syncAllSlots(slotOf: (layerIdx: number, expertId: number) => number): void {
		this.assertAlive();
		for (let l = 0; l < this.numLayers; l++) {
			const base = l * this.expertsPerLayer;
			for (let e = 0; e < this.expertsPerLayer; e++) {
				const s = slotOf(l, e);
				this.slotMapShadow[base + e] = Number.isInteger(s) && s >= 0 && s < BOUNDED_GATE_MISS ? s >>> 0 : BOUNDED_GATE_MISS;
			}
		}
		this.device.queue.writeBuffer(this.slotMapBuf, 0, this.slotMapShadow.buffer as ArrayBuffer, 0, this.slotMapShadow.byteLength);
	}

	/** Read-only view of the CPU shadow `slotMap` (for diagnostics and parity assertions). */
	getSlotMapSnapshot(): Uint32Array {
		return this.slotMapShadow.slice();
	}

	/** Reset the segment recorder and emit the 1-workgroup init dispatch at the top of `pass`. */
	beginSubmission(pass: GPUComputePassEncoder): void {
		this.assertAlive();
		this.recorder.reset(false);
		pass.setPipeline(this.initPipe);
		pass.setBindGroup(0, this.initBg);
		pass.dispatchWorkgroups(1);
	}

	/**
	 * Track 6v: Reset the segment recorder in pre-gated mode and emit the 1-workgroup chained init
	 * dispatch at the top of `pass`, carrying over any halt from `prevGate` (which must be a distinct
	 * gate instance submitted earlier on the same queue). Every dispatch from embed onward routes
	 * through `activeIndirectBuf`, so a predecessor halt turns this entire submission into a 0-workgroup no-op.
	 */
	beginChainedSubmission(pass: GPUComputePassEncoder, prevGate: BoundedIndirectGate): void {
		this.assertAlive();
		prevGate.assertAlive();
		if (prevGate === this) {
			throw new RangeError("BoundedIndirectGate.beginChainedSubmission requires a distinct prevGate");
		}
		if (this.cachedChainPrev !== prevGate || !this.cachedChainBg) {
			this.cachedChainBg = this.device.createBindGroup({
				layout: this.chainInitPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: this.initParamsBuf } },
					{ binding: 1, resource: { buffer: prevGate.gateStateBuf } },
					{ binding: 2, resource: { buffer: this.gateStateBuf } },
					{ binding: 3, resource: { buffer: this.templateIndirectBuf } },
					{ binding: 4, resource: { buffer: this.activeIndirectBuf } },
				],
			});
			this.cachedChainPrev = prevGate;
		}
		this.recorder.reset(true);
		pass.setPipeline(this.chainInitPipe);
		pass.setBindGroup(0, this.cachedChainBg);
		pass.dispatchWorkgroups(1);
	}

	/**
	 * Emit an expert gate right after `visitIdx`'s router TopK wrote `RouterIds`.
	 * All subsequent dispatches routed through `dispatchGated` / `wrapPass` belong to this segment
	 * until the next `encodeExpertGate` call.
	 */
	encodeExpertGate(pass: GPUComputePassEncoder, visitIdx: number, layerIdx: number): void {
		this.assertAlive();
		if (!Number.isInteger(visitIdx) || visitIdx < 0 || visitIdx >= this.numVisits) {
			throw new RangeError(`visitIdx (${visitIdx}) out of bounds [0, ${this.numVisits})`);
		}
		if (!Number.isInteger(layerIdx) || layerIdx < 0 || layerIdx >= this.numLayers) {
			throw new RangeError(`layerIdx (${layerIdx}) out of bounds [0, ${this.numLayers})`);
		}
		const gateIdx = this.recorder.openGate(visitIdx, layerIdx);
		pass.setPipeline(this.gatePipe);
		pass.setBindGroup(0, this.gateBgs[gateIdx]!);
		pass.dispatchWorkgroups(1);
	}

	/**
	 * Dispatch `(x, y, z)` directly while in unconditional segment 0, or through `activeIndirectBuf`
	 * once at least one expert gate has been encoded in this submission.
	 */
	dispatchGated(pass: GPUComputePassEncoder, x: number, y = 1, z = 1): void {
		this.assertAlive();
		const byteOffset = this.recorder.allocDispatchOffset(x, y, z);
		if (byteOffset < 0) {
			pass.dispatchWorkgroups(x, y, z);
		} else {
			pass.dispatchWorkgroupsIndirect(this.activeIndirectBuf, byteOffset);
		}
	}

	/**
	 * Lightweight `GPUComputePassEncoder` proxy that redirects `dispatchWorkgroups(x, y, z)` through
	 * `dispatchGated`. Pre-binds hot pass methods once per pass to avoid per-dispatch allocations.
	 */
	wrapPass(pass: GPUComputePassEncoder): GPUComputePassEncoder {
		const setPipeline = pass.setPipeline.bind(pass);
		const setBindGroup = pass.setBindGroup.bind(pass);
		const dispatchWorkgroups = (x: number, y = 1, z = 1) => {
			this.dispatchGated(pass, x, y, z);
		};
		const dispatchWorkgroupsIndirect = (buf: GPUBuffer, offset: number) => {
			this.assertAlive();
			if (this.recorder.isGated) {
				throw new Error("BoundedIndirectGate: ungated dispatchWorkgroupsIndirect is not allowed inside a gated segment");
			}
			pass.dispatchWorkgroupsIndirect(buf, offset);
		};
		return new Proxy(pass, {
			get: (target, prop, receiver) => {
				if (prop === "dispatchWorkgroups") return dispatchWorkgroups;
				if (prop === "setPipeline") return setPipeline;
				if (prop === "setBindGroup") return setBindGroup;
				if (prop === "dispatchWorkgroupsIndirect") return dispatchWorkgroupsIndirect;
				const val = Reflect.get(target, prop, receiver);
				return typeof val === "function" ? val.bind(target) : val;
			},
		});
	}

	/**
	 * Upload `InitParams`, `TemplateIndirect`, and `GateParams` for the recorded submission, skipping
	 * read-only GPU buffers whose contents are identical to the previous submission (`0` writes on
	 * unchanged steady-state hit tokens). MUST be called after all dispatches are recorded and BEFORE `queue.submit`.
	 */
	flushUploads(): { readonly usedSlots: number; readonly gateCount: number; readonly writes: number } {
		this.assertAlive();
		const usedSlots = this.recorder.usedSlots;
		const preSegSlots = this.recorder.preSegSlots;
		const gates = this.recorder.gates;
		const uStride = this.uAlign >>> 2;
		let writes = 0;

		if (usedSlots !== this.uploadedInitUsedSlots || preSegSlots !== this.uploadedInitPreSegSlots) {
			this.initParamsStage[0] = usedSlots * 3;
			this.initParamsStage[1] = preSegSlots * 3;
			this.initParamsStage[2] = 0;
			this.initParamsStage[3] = 0;
			this.device.queue.writeBuffer(this.initParamsBuf, 0, this.initParamsStage.buffer as ArrayBuffer, 0, BOUNDED_GATE_INIT_PARAMS_BYTES);
			this.uploadedInitUsedSlots = usedSlots;
			this.uploadedInitPreSegSlots = preSegSlots;
			writes++;
		}

		if (usedSlots > 0) {
			const len = usedSlots * 3;
			const src = this.recorder.templateU32;
			const prev = this.uploadedTemplateU32;
			let templateDirty = len !== this.uploadedTemplateLen;
			if (!templateDirty) {
				for (let i = 0; i < len; i++) {
					if (src[i] !== prev[i]) {
						templateDirty = true;
						break;
					}
				}
			}
			if (templateDirty) {
				prev.set(src.subarray(0, len));
				this.uploadedTemplateLen = len;
				this.device.queue.writeBuffer(
					this.templateIndirectBuf,
					0,
					src.buffer as ArrayBuffer,
					0,
					usedSlots * 12,
				);
				writes++;
			}
		}

		if (gates.length > 0) {
			const meta = this.uploadedGateMeta;
			let gatesDirty = gates.length !== this.uploadedGateCount;
			if (!gatesDirty) {
				for (let i = 0; i < gates.length; i++) {
					const g = gates[i]!;
					const m = i * 4;
					if (
						meta[m] !== (g.visitIdx >>> 0) ||
						meta[m + 1] !== (g.layerIdx >>> 0) ||
						meta[m + 2] !== (g.segStartSlot >>> 0) ||
						meta[m + 3] !== (g.segSlotCount >>> 0)
					) {
						gatesDirty = true;
						break;
					}
				}
			}
			if (gatesDirty) {
				for (let i = 0; i < gates.length; i++) {
					const g = gates[i]!;
					const base = i * uStride;
					const m = i * 4;
					const vIdx = g.visitIdx >>> 0;
					const lIdx = g.layerIdx >>> 0;
					const sStart = g.segStartSlot >>> 0;
					const sCount = g.segSlotCount >>> 0;
					meta[m] = vIdx;
					meta[m + 1] = lIdx;
					meta[m + 2] = sStart;
					meta[m + 3] = sCount;
					this.gateParamsStage[base] = vIdx;
					this.gateParamsStage[base + 1] = lIdx;
					this.gateParamsStage[base + 2] = this.expertsPerLayer >>> 0;
					this.gateParamsStage[base + 3] = this.topK >>> 0;
					this.gateParamsStage[base + 4] = sStart;
					this.gateParamsStage[base + 5] = sCount;
					this.gateParamsStage[base + 6] = 0;
					this.gateParamsStage[base + 7] = 0;
				}
				this.uploadedGateCount = gates.length;
				this.device.queue.writeBuffer(
					this.gateParamsBuf,
					0,
					this.gateParamsStage.buffer as ArrayBuffer,
					0,
					gates.length * this.uAlign,
				);
				writes++;
			}
		}

		this._lastFlushWrites = writes;
		this._totalFlushWrites += writes;
		return { usedSlots, gateCount: gates.length, writes };
	}

	/**
	 * Copy `GateState`, `HitLog`, and an optional 4-byte `extraTokenBuf` (e.g., `argmaxTokenBuf`)
	 * into `readbackBuf` so the caller pays only ONE `mapAsync` for the entire submission.
	 */
	encodeReadback(enc: GPUCommandEncoder, extraTokenBuf?: GPUBuffer, extraTokenOffset = 0): void {
		this.assertAlive();
		const hitLogBytes = this.numVisits * this.topK * 4;
		enc.copyBufferToBuffer(this.gateStateBuf, 0, this.readbackBuf, 0, BOUNDED_GATE_STATE_BYTES);
		enc.copyBufferToBuffer(this.hitLogBuf, 0, this.readbackBuf, BOUNDED_GATE_STATE_BYTES, hitLogBytes);
		if (extraTokenBuf) {
			if (
				!Number.isSafeInteger(extraTokenOffset) ||
				extraTokenOffset < 0 ||
				extraTokenOffset % 4 !== 0 ||
				extraTokenOffset + 4 > extraTokenBuf.size
			) {
				throw new RangeError(
					`extraTokenOffset (${extraTokenOffset}) must be 4-byte aligned within extraTokenBuf (${extraTokenBuf.size} B)`,
				);
			}
			enc.copyBufferToBuffer(extraTokenBuf, extraTokenOffset, this.readbackBuf, BOUNDED_GATE_STATE_BYTES + hitLogBytes, 4);
		} else {
			enc.clearBuffer(this.readbackBuf, BOUNDED_GATE_STATE_BYTES + hitLogBytes, 4);
		}
	}

	/** Map `readbackBuf`, parse `GateState + HitLog + extraToken`, and unmap cleanly. */
	async readStatus(): Promise<BoundedGateReadback> {
		this.assertAlive();
		await this.readbackBuf.mapAsync(GPUMapMode.READ);
		this.assertAlive();
		try {
			const raw = new Uint32Array(this.readbackBuf.getMappedRange()).slice(0, this.readbackU32Count);
			return parseBoundedGateReadback(raw, this.numVisits, this.topK);
		} finally {
			if (!this.destroyed) this.readbackBuf.unmap();
		}
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.cachedChainPrev = null;
		this.cachedChainBg = null;
		for (const b of this.ownedBuffers) b.destroy();
	}

	private assertAlive(): void {
		if (this.destroyed) throw new Error("BoundedIndirectGate has been destroyed");
	}
}
