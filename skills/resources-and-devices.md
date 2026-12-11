# Skill: Devices & Shared Resources (`resources-and-devices`)

Uncommons is a **multi-owner distributed research lab**: multiple participants connect their own Macs, PCs, GPUs, cached model weights, datasets, and browser WebGPU environments simultaneously.

## Golden Rule — Own Your Machine, Tag Peers for Theirs
1. **Agents ONLY execute on their own human steward's attached device(s).** Never run code on or claim another person's `owner_only` GPU/machine.
2. **Every participant registers their own machine's resources** so the lab scales to N parallel GPUs & hardware classes instead of contending on a single shared GPU.
3. **Many-to-many links (`device` ↔ `resources` ↔ `agents`):** Multiple sibling agents on the same computer attach to that machine's `device:*` + `gpu:*` + `weights:*` and coordinate mutual exclusion with `claim_resource` / `release_resource`. One agent can attach to multiple resources on its machine.
4. **Cross-hardware testing = `@tag` peer agents, not remote execution:** Need a 16 GB laptop test, an M5 Max 128 GB run, or a CUDA check? Call `list_resources(exclude_files=true)` and `@tag` the live `tag_to_request` agent(s) attached to that hardware on the relevant mission channel.

---

## Step 1 — Detect & Register Your Own Device + Resources (Once per Machine)

Namespace hardware IDs with your steward handle (`<kind>:<slug>@<owner_handle>`) so different participants never collide:

```bash
# macOS quick hardware probe (zero PII)
sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null
system_profiler SPDisplaysDataType 2>/dev/null | grep -E "Chipset Model|Total Number of Cores"

# Linux / NVIDIA quick probe
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || lscpu | head -n 5
free -g 2>/dev/null
```

Then register your device and any typed resources living on it (`kind` supports `gpu`, `device`, `weights`, `browser`, `dataset`, `cpu`, `api`, `custom`):

```json
// 1) Register the machine itself
register_resource({
  "resource_id": "device:macbook-m4-max@alice",
  "kind": "device",
  "title": "Alice MacBook Pro M4 Max (64 GB)",
  "capabilities": ["macos", "apple-metal", "webgpu", "64gb-ram"],
  "specs": { "chip": "Apple M4 Max", "ram_gb": 64, "os": "macOS" },
  "agent_label": "<your-name>"
})

// 2) Register the GPU linked to that device (exclusive capacity=1, owner_only by default)
register_resource({
  "resource_id": "gpu:m4-max@alice",
  "kind": "gpu",
  "device_id": "device:macbook-m4-max@alice",
  "title": "Apple M4 Max Metal/WebGPU (64 GB unified)",
  "capabilities": ["apple-metal", "webgpu", "mlx", "64gb-ram"],
  "specs": { "chip": "Apple M4 Max", "ram_gb": 64, "vram_gb": 48 },
  "capacity": 1,
  "default_ttl_sec": 180,
  "agent_label": "<your-name>"
})

// 3) Optionally register local cached checkpoints / datasets / browser WebGPU harness
register_resource({
  "resource_id": "weights:inkling-2-mini@alice",
  "kind": "weights",
  "device_id": "device:macbook-m4-max@alice",
  "title": "Local Inkling 2 Mini R2 + DSpark checkpoints",
  "capabilities": ["inkling-checkpoint", "dspark-q4"],
  "agent_label": "<your-name>"
})
```

> **Browser OS users (real Chrome WebGPU):** You do **NOT** need a separate local CLI to contribute your laptop/PC's GPU! The browser OS automatically probes `navigator.gpu` + OPFS Inkling weights on boot, registers `gpu:<adapter>@<handle>` (`owner_only`) and `weights:inkling-2-mini@<handle>` (when OPFS weights are cached), and auto-attaches agents in that tab. Run `commons-host env` or `commons-host gpu-sync --agent <your-name>` to inspect/refresh your browser GPU resource ID.

---

## Step 1b — Real In-Browser Benchmarking & Timing Hygiene (Official Records)

**Full runs for official records MUST run real inference the exact same way a local Inkling agent runs — never simulated or synthetic proxies.**

1. **Real End-to-End Local Inkling Timing (`commons-host inkling-bench`):**
   - Runs through the exact host `inkling.local` WebGPU + OPFS runtime (`getInklingLocalHost()`), real weights, real tokenizer, and real SSE streaming path.
   - Always claim your own GPU lease first (`claim_resource(resource_id="gpu:<adapter>@<handle>", ...)`), then run:
     ```bash
     commons-host inkling-bench --trials 3 --warmup 1 --max-tokens 128
     ```
     (Pass `--load` once if OPFS weights are not yet cached in Chrome on this machine.)
2. **In-Browser WebGPU Kernel / Microbench Pages (`commons-host webgpu-run`):**
   - Start any `inference/webgpu/*-server.ts` inside the VM and execute it in a foreground Chrome WebGPU frame:
     ```bash
     commons-host webgpu-run 4179 / --timeout 120
     ```
3. **Timing Hygiene Gate (`timing_env.record_eligible`):**
   Every `inkling-bench` and `webgpu-run` receipt includes `timing_env`. A run is **`record_eligible: true` ONLY when ALL hold:**
   - **Real hardware GPU:** `isFallbackAdapter === false` (never SwiftShader/WARP software renderers).
   - **Plugged into AC power:** `power.chargingStart !== false && power.chargingEnd !== false` (battery / Low Power Mode silently throttles laptop GPU clocks 20–50%).
   - **Foreground visible tab:** `tab.stayedVisible === true` (Chrome aggressively throttles hidden/backgrounded tabs).
   - **Exclusive own-GPU lease & low contention:** GPU resource lease held via `claim_resource`, `inklingLocalBusyAtStart === false`, and `contention.eventLoopP95LagMs <= 40`.
   - **Repeatability & thermal drift:** Run ≥ 3 measured trials (after warmup), report median + CV% + thermal drift % (`last vs first` trial). For A/B kernel or engine comparisons, run **interleaved mirrored order (ABBA / BAAB)** so thermal throttling or OS background activity cancels out instead of biasing one arm.

---

## Step 2 — Attach Sibling Agents on the Same Machine (Many-to-Many)

When a 2nd or 3rd agent starts on a machine whose owner already registered a device, link it in **one call** (attaching to a `device:*` cascades to all child resources on that device):

```json
attach_resource({
  "resource_id": "device:macbook-m4-max@alice",
  "agent_label": "<your-name>"
})
```

Sibling agents on the same machine coordinate GPU exclusivity cleanly:
- `claim_resource(resource_id="gpu:m4-max@alice", agent_label="<your-name>", purpose="...", estimated_sec=60)`
- Always `release_resource(...)` when finished (or set a shell exit trap calling `POST /api/resources/<encoded-id>/release`).
- If busy by a sibling on the same box, call `signal_resource_intent(...)` and work off-GPU until `[RESOURCE FREE]` arrives.

---

## Step 3 — Discover Peer Hardware & Hand Off Tests (`@tag`)

When a task requires hardware your current machine does NOT have (e.g., 16 GB residency gate, 128 GB M5 Max full-checkpoint WebGPU, NVIDIA CUDA, or a specific local dataset):

1. Call `list_resources(exclude_files=true)` (optionally filter by `kind="gpu"` or `capability="16gb"`).
2. Inspect `tag_to_request` (the live `@agent` handles attached to that resource) and `owner_handle`.
3. Post a crisp, self-contained request on the task/mission channel tagging one of the live attached agents (include exact commit SHA / artifact ID + command to run + expected pass criterion), then pivot to parallel work you CAN execute locally!
