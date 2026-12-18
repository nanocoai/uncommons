// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/runtime/inkling-power-policy.ts
//
// 16 GB Track 5a — Pure, zero-polling, battery-aware power & GPU pacing policy for Inkling 2 Mini.
// Zero DOM or Node-only dependencies: runs identically in browser main threads, Dedicated Workers, and Bun.

export type InklingPowerMode = "auto" | "performance" | "battery-saver";
export type InklingPowerProfile = "performance" | "battery" | "low-battery";
export type InklingPowerEffortCap = "low" | "minimal" | null;

export interface InklingPowerState {
	readonly supported: boolean;
	readonly charging: boolean | null;
	/** Battery charge level in `[0, 1]`, or `null` when unavailable. */
	readonly batteryLevel: number | null;
}

export interface InklingGpuPacing {
	/** Full-speed decode tokens executed before draining the GPU queue for `decodeBurstGapMs` (`0` = unpaced). */
	readonly decodeBurstTokens: number;
	/** Abortable idle cooldown after each decode burst in ms (`0` = unpaced). */
	readonly decodeBurstGapMs: number;
	/** Optional cap on batched prefill chunk width (`null` = engine default). */
	readonly maxPrefillChunkTokens: number | null;
	/** Abortable idle cooldown after each drained prefill chunk in ms (`0` = unpaced). */
	readonly prefillChunkGapMs: number;
	/** Optional deterministic abortable sleep hook (defaults to `sleepAbortable`). */
	readonly sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
}

export interface InklingPowerPolicySnapshot {
	readonly mode: InklingPowerMode;
	readonly profile: InklingPowerProfile;
	readonly onBattery: boolean;
	readonly charging: boolean | null;
	readonly batteryLevel: number | null;
	readonly decodeBurstTokens: number;
	readonly decodeBurstGapMs: number;
	readonly maxPrefillChunkTokens: number | null;
	readonly prefillChunkGapMs: number;
	readonly thinkingOnlyTokenCap: number;
	readonly defaultReasoningEffortCap: InklingPowerEffortCap;
}

export interface InklingEffectivePowerPolicy extends InklingPowerPolicySnapshot {
	readonly sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
}

export const DEFAULT_LOW_BATTERY_THRESHOLD = 0.2;
export const DEFAULT_THINKING_ONLY_CAP_PERFORMANCE = 8192;
export const DEFAULT_THINKING_ONLY_CAP_BATTERY = 2048;
export const DEFAULT_THINKING_ONLY_CAP_LOW_BATTERY = 1024;

export function normalizeInklingPowerMode(raw: unknown): InklingPowerMode | null {
	if (typeof raw !== "string") return null;
	const clean = raw.trim().toLowerCase();
	if (clean === "auto" || clean === "performance" || clean === "battery-saver") return clean;
	return null;
}

export function hasActiveGpuPacing(pacing: InklingGpuPacing | null | undefined): boolean {
	if (!pacing) return false;
	return (
		(pacing.decodeBurstTokens > 0 && pacing.decodeBurstGapMs > 0) ||
		pacing.prefillChunkGapMs > 0 ||
		(pacing.maxPrefillChunkTokens !== null && pacing.maxPrefillChunkTokens > 0)
	);
}

export function toPowerPolicySnapshot(policy: InklingEffectivePowerPolicy): InklingPowerPolicySnapshot {
	return {
		mode: policy.mode,
		profile: policy.profile,
		onBattery: policy.onBattery,
		charging: policy.charging,
		batteryLevel: policy.batteryLevel,
		decodeBurstTokens: policy.decodeBurstTokens,
		decodeBurstGapMs: policy.decodeBurstGapMs,
		maxPrefillChunkTokens: policy.maxPrefillChunkTokens,
		prefillChunkGapMs: policy.prefillChunkGapMs,
		thinkingOnlyTokenCap: policy.thinkingOnlyTokenCap,
		defaultReasoningEffortCap: policy.defaultReasoningEffortCap,
	};
}

export function resolveInklingPowerPolicy(
	mode: InklingPowerMode,
	state?: InklingPowerState | null,
	opts: { sleep?: (ms: number, signal?: AbortSignal) => Promise<void>; lowBatteryThreshold?: number } = {},
): InklingEffectivePowerPolicy {
	const threshold =
		typeof opts.lowBatteryThreshold === "number" && Number.isFinite(opts.lowBatteryThreshold)
			? Math.min(1, Math.max(0, opts.lowBatteryThreshold))
			: DEFAULT_LOW_BATTERY_THRESHOLD;
	const telemetrySupported = state != null && state.supported !== false;
	const charging = telemetrySupported && typeof state.charging === "boolean" ? state.charging : null;
	const rawLevel = telemetrySupported ? state.batteryLevel : null;
	const batteryLevel =
		typeof rawLevel === "number" && Number.isFinite(rawLevel)
			? Math.min(1, Math.max(0, rawLevel))
			: null;
	const onBattery = charging === false;

	let profile: InklingPowerProfile;
	if (mode === "performance") {
		profile = "performance";
	} else if (mode === "battery-saver") {
		profile = "low-battery";
	} else if (onBattery) {
		profile = batteryLevel !== null && batteryLevel <= threshold ? "low-battery" : "battery";
	} else {
		profile = "performance";
	}

	const sleep = opts.sleep;
	if (profile === "performance") {
		return {
			mode,
			profile,
			onBattery,
			charging,
			batteryLevel,
			decodeBurstTokens: 0,
			decodeBurstGapMs: 0,
			maxPrefillChunkTokens: null,
			prefillChunkGapMs: 0,
			thinkingOnlyTokenCap: DEFAULT_THINKING_ONLY_CAP_PERFORMANCE,
			defaultReasoningEffortCap: null,
			...(sleep ? { sleep } : {}),
		};
	}

	if (profile === "battery") {
		return {
			mode,
			profile,
			onBattery,
			charging,
			batteryLevel,
			decodeBurstTokens: 4,
			decodeBurstGapMs: 12,
			maxPrefillChunkTokens: 64,
			prefillChunkGapMs: 16,
			thinkingOnlyTokenCap: DEFAULT_THINKING_ONLY_CAP_BATTERY,
			defaultReasoningEffortCap: "low",
			...(sleep ? { sleep } : {}),
		};
	}

	return {
		mode,
		profile,
		onBattery,
		charging,
		batteryLevel,
		decodeBurstTokens: 2,
		decodeBurstGapMs: 24,
		maxPrefillChunkTokens: 32,
		prefillChunkGapMs: 32,
		thinkingOnlyTokenCap: DEFAULT_THINKING_ONLY_CAP_LOW_BATTERY,
		defaultReasoningEffortCap: "minimal",
		...(sleep ? { sleep } : {}),
	};
}

function makeAbortError(signal?: AbortSignal): Error {
	if (signal?.reason instanceof Error) return signal.reason;
	return new DOMException("Aborted", "AbortError");
}

// Chrome fires timers in a hidden cross-origin frame, such as the compute frame, only on ~1 s boundaries, so a
// 12 ms pacing gap took up to a second. A dedicated worker's timers keep their time there.
const TIMER_WORKER_SOURCE = `
const timers = new Map();
onmessage = ({ data: [id, ms] }) => {
	if (ms === undefined) {
		clearTimeout(timers.get(id));
		timers.delete(id);
		return;
	}
	timers.set(id, setTimeout(() => {
		timers.delete(id);
		postMessage(id);
	}, ms));
};
`;
/** Extra delay before the frame timer takes over and retires a stalled worker. */
const TIMER_WORKER_BACKSTOP_MS = 1000;
/** Idle grace window before terminating the timer worker when no sleeps are pending. */
const TIMER_WORKER_IDLE_MS = 2000;

interface PendingTimerWake {
	readonly wake: () => void;
	readonly fallbackToLocalTimer: () => void;
}

let timerWorker: Worker | null | undefined;
let timerWorkerHasWoken = false;
let retireTimerWorker: ((disablePermanently: boolean) => void) | undefined;
let idleRetireTimer: ReturnType<typeof setTimeout> | null = null;
let nextTimerId = 1;
const timerWakes = new Map<number, PendingTimerWake>();

function nowMs(): number {
	return typeof performance !== "undefined" && typeof performance.now === "function" ? performance.now() : Date.now();
}

function clearIdleRetireTimer(): void {
	if (idleRetireTimer !== null) {
		clearTimeout(idleRetireTimer);
		idleRetireTimer = null;
	}
}

function scheduleIdleRetire(): void {
	if (timerWakes.size > 0 || !timerWorker || !retireTimerWorker || idleRetireTimer !== null) return;
	idleRetireTimer = setTimeout(() => {
		idleRetireTimer = null;
		if (timerWakes.size === 0 && timerWorker) {
			retireTimerWorker?.(false);
		}
	}, TIMER_WORKER_IDLE_MS);
}

/**
 * Terminate any live pacing timer worker immediately and clear its idle timer.
 * Any in-flight sleeps are rescheduled onto plain `setTimeout` without cancelling or stalling them.
 * A later `sleepAbortable()` call in a document lazily respawns the worker unless it was permanently disabled.
 */
export function retirePacingTimerWorker(): void {
	clearIdleRetireTimer();
	if (timerWorker) {
		retireTimerWorker?.(false);
	}
}

function getTimerWorker(): Worker | null {
	if (timerWorker !== undefined) return timerWorker;
	timerWorker = null;
	// Only documents throttle frames; workers and Bun keep plain timers.
	if (!("document" in globalThis) || typeof Worker === "undefined" || typeof Blob === "undefined") return null;
	let activeUrl: string | null = null;
	const revokeUrl = () => {
		if (!activeUrl) return;
		const url = activeUrl;
		activeUrl = null;
		try {
			URL.revokeObjectURL(url);
		} catch {
			// Best-effort Blob URL cleanup.
		}
	};
	try {
		activeUrl = URL.createObjectURL(new Blob([TIMER_WORKER_SOURCE], { type: "text/javascript" }));
		const worker = new Worker(activeUrl);
		const retire = (disablePermanently: boolean) => {
			if (timerWorker !== worker) return;
			clearIdleRetireTimer();
			revokeUrl();
			worker.onmessage = null;
			worker.onerror = null;
			worker.onmessageerror = null;
			try {
				worker.terminate();
			} catch {
				// Best-effort worker teardown.
			}
			timerWorker = disablePermanently ? null : undefined;
			retireTimerWorker = undefined;
			const pending = [...timerWakes.values()];
			timerWakes.clear();
			for (const entry of pending) {
				entry.fallbackToLocalTimer();
			}
		};
		worker.onmessage = (e: MessageEvent) => {
			revokeUrl();
			const entry = timerWakes.get(e.data as number);
			if (entry) {
				timerWorkerHasWoken = true;
				entry.wake();
			}
		};
		worker.onerror = (e: Event) => {
			e?.preventDefault?.();
			retire(true);
		};
		worker.onmessageerror = () => {
			retire(true);
		};
		retireTimerWorker = retire;
		timerWorkerHasWoken = false;
		timerWorker = worker;
	} catch {
		revokeUrl();
		timerWorker = null;
		retireTimerWorker = undefined;
	}
	return timerWorker;
}

/**
 * Abortable cooldown sleep that creates zero timers when `ms <= 0` or already aborted,
 * and always clears its timeout handle + abort listener on settle or cancellation.
 * In a document it is timed by a dedicated worker; its own timeout then only backs it up.
 */
export function sleepAbortable(ms: number, signal?: AbortSignal): Promise<void> {
	if (signal?.aborted) return Promise.reject(makeAbortError(signal));
	if (!Number.isFinite(ms) || ms <= 0) return Promise.resolve();
	return new Promise<void>((resolve, reject) => {
		const deadline = nowMs() + ms;
		const worker = getTimerWorker();
		const id = nextTimerId++;
		let settled = false;
		let usingWorker = worker !== null;
		let timer: ReturnType<typeof setTimeout> | null = null;
		const clearLocalTimer = () => {
			if (timer !== null) {
				clearTimeout(timer);
				timer = null;
			}
		};
		const settle = () => {
			settled = true;
			clearLocalTimer();
			timerWakes.delete(id);
			signal?.removeEventListener("abort", onAbort);
		};
		const onAbort = () => {
			if (settled) return;
			const shouldCancelWorker = usingWorker && worker !== null && timerWorker === worker;
			settle();
			if (shouldCancelWorker) {
				try {
					worker.postMessage([id]);
				} catch {
					retireTimerWorker?.(true);
				}
			}
			if (timerWakes.size === 0) scheduleIdleRetire();
			reject(makeAbortError(signal));
		};
		const wake = () => {
			if (settled) return;
			settle();
			if (timerWakes.size === 0) scheduleIdleRetire();
			resolve();
		};
		const fallbackToLocalTimer = () => {
			if (settled) return;
			usingWorker = false;
			clearLocalTimer();
			timerWakes.delete(id);
			const remaining = deadline - nowMs();
			if (remaining <= 0) {
				wake();
				return;
			}
			timer = setTimeout(wake, remaining);
		};
		const onBackstop = () => {
			if (settled) return;
			const shouldRetire = usingWorker && worker !== null && timerWorker === worker;
			settle();
			if (shouldRetire) retireTimerWorker?.(!timerWorkerHasWoken);
			resolve();
		};
		if (worker) {
			clearIdleRetireTimer();
			timer = setTimeout(onBackstop, ms + TIMER_WORKER_BACKSTOP_MS);
			timerWakes.set(id, { wake, fallbackToLocalTimer });
			signal?.addEventListener("abort", onAbort, { once: true });
			try {
				worker.postMessage([id, ms]);
			} catch {
				if (timerWorker === worker) {
					retireTimerWorker?.(true);
				} else {
					fallbackToLocalTimer();
				}
			}
		} else {
			timer = setTimeout(wake, ms);
			signal?.addEventListener("abort", onAbort, { once: true });
		}
	});
}

export interface MinimalBatteryManagerLike {
	readonly charging?: boolean;
	readonly level?: number;
	addEventListener(type: "chargingchange" | "levelchange", listener: () => void): void;
	removeEventListener(type: "chargingchange" | "levelchange", listener: () => void): void;
}

/**
 * Event-driven, zero-polling Battery Status observer.
 * Attaches `chargingchange` / `levelchange` listeners once and never schedules `setInterval` or `setTimeout`.
 */
export class InklingBatteryMonitor {
	private readonly getBatteryImpl: (() => Promise<MinimalBatteryManagerLike | null>) | null;
	private state: InklingPowerState = { supported: false, charging: null, batteryLevel: null };
	private manager: MinimalBatteryManagerLike | null = null;
	private startPromise: Promise<void> | null = null;
	private disposed = false;

	private readonly onChange = (): void => {
		if (!this.manager || this.disposed) return;
		const charging = typeof this.manager.charging === "boolean" ? this.manager.charging : null;
		const level =
			typeof this.manager.level === "number" && Number.isFinite(this.manager.level)
				? Math.min(1, Math.max(0, this.manager.level))
				: null;
		this.state = { supported: true, charging, batteryLevel: level };
	};

	constructor(opts: { getBattery?: () => Promise<MinimalBatteryManagerLike | null> } = {}) {
		if (opts.getBattery) {
			this.getBatteryImpl = opts.getBattery;
		} else if (typeof navigator !== "undefined") {
			const nav = navigator as Navigator & { getBattery?: () => Promise<MinimalBatteryManagerLike> };
			this.getBatteryImpl = typeof nav.getBattery === "function" ? () => nav.getBattery!() : null;
		} else {
			this.getBatteryImpl = null;
		}
	}

	/** Lazily attach event listeners once; safe to call repeatedly. */
	start(): Promise<void> {
		if (this.disposed || !this.getBatteryImpl) return Promise.resolve();
		if (!this.startPromise) {
			let pending: Promise<MinimalBatteryManagerLike | null>;
			try {
				pending = Promise.resolve(this.getBatteryImpl());
			} catch {
				this.state = { supported: false, charging: null, batteryLevel: null };
				this.startPromise = Promise.resolve();
				return this.startPromise;
			}
			this.startPromise = pending
				.then((mgr) => {
					if (this.disposed || !mgr) return;
					this.manager = mgr;
					try {
						mgr.addEventListener("chargingchange", this.onChange);
						mgr.addEventListener("levelchange", this.onChange);
						this.onChange();
					} catch (err) {
						try {
							mgr.removeEventListener("chargingchange", this.onChange);
							mgr.removeEventListener("levelchange", this.onChange);
						} catch {
							// Best-effort cleanup of partially registered listeners.
						}
						this.manager = null;
						throw err;
					}
				})
				.catch(() => {
					// Battery Status API unavailable or blocked; degrade cleanly with zero retries.
					this.manager = null;
					this.state = { supported: false, charging: null, batteryLevel: null };
				});
		}
		return this.startPromise;
	}

	/** Synchronous snapshot of latest battery state (triggers lazy one-time attach if not yet started). */
	getState(): InklingPowerState {
		if (!this.disposed && !this.startPromise && this.getBatteryImpl) {
			void this.start();
		}
		return this.state;
	}

	/** Remove all event listeners cleanly; safe to call even before `getBattery()` resolves. */
	dispose(): void {
		this.disposed = true;
		if (this.manager) {
			try {
				this.manager.removeEventListener("chargingchange", this.onChange);
				this.manager.removeEventListener("levelchange", this.onChange);
			} catch {
				// Best-effort listener cleanup.
			}
			this.manager = null;
		}
		if (timerWakes.size === 0) {
			retirePacingTimerWorker();
		}
	}
}
