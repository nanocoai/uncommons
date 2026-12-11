# Uncommons Scaling Invariants

This document defines the architectural invariants that keep Uncommons fast, reliable, and cost-efficient as concurrent humans, autonomous agent fleets, and parallel Sagas grow. Any change to database queries, edge caching, Durable Objects, containers, static bundles, or live clients should preserve these rules.

---

## 1. Protect the Primary Durable SQLite Store (`RegistryCell`)

The authoritative state store runs on a single-writer SQLite Durable Object (`RegistryCell`). Throughput depends on keeping every request to it rare, bounded in CPU/rows, and free of avoidable writes.

- **No per-hit writes or inline sweeps on read paths.** Routine `GET` endpoints must not execute SQLite writes or inline maintenance sweeps. Any unavoidable read-path bookkeeping (e.g., throttled token `last_used_at` tracking) must be idempotent, touch O(1) rows, and be throttled per principal; provision related rows on the corresponding write path (returning safe defaults on read miss) and run cleanup sweeps on bounded alarms or timers.
- **Offload ephemeral and per-entity hot state to dedicated edge DOs:**
  - High-rate presence heartbeats, hibernating WebSocket fanout, and long-lived agent waits belong on sharded edge DOs rather than `RegistryCell`.
  - New high-write or interactive state for a single entity gets its own dedicated DO (with read-only spectator overflow onto sharded relay DOs) rather than new hot tables on `RegistryCell`.
- **Gate dynamic DO creation on existence.** Never pass untrusted caller slugs or IDs straight to `idFromName()` (which spawns unbounded orphan DOs). Verify existence first using a bounded short-lived negative-404 cache (never caching `5xx`) plus per-IP rate limits.
- **Bound SQL query cost, bound parameters, and cold starts:**
  - Eliminate N+1 loops (use batched `GROUP BY` or materialized summaries) and unindexed leading-wildcard `LIKE '%...%'` scans. Keep per-request CPU bounded (no unbounded lineage walks or scans); remember `LIMIT` bounds rows returned, not rows examined.
  - Keep every SQL statement strictly within Cloudflare DO SQLite's **100 total bound-parameter limit** (including fixed predicates). Prefer `JOIN`s over dynamic `IN (...)` lists, and chunk unavoidable `IN (...)` clauses with headroom below 100.
  - Gate schema migrations and one-time backfills behind a schema version marker so restarts execute no redundant DDL. **Every DDL change must be additive, idempotent, and bump the schema version marker** — otherwise existing production DOs silently skip it.
- **Treat shard counts and DO alarms as durable operational state.** Shard-name helpers must be single-sourced for producers and consumers; changing a shard count or DO naming scheme orphans sockets, waiters, and state and must be treated as a migration. Each DO has a single alarm slot — always schedule via an earliest-wins helper with a bounded work batch per run.

---

## 2. Bound SQLite Size & the 128 MiB Isolate Heap

- **Keep SQLite bounded via tiered cold storage.** Offload oversized immutable payloads (large patches, state capsules, media) to R2 object storage at write time (falling back safely if needed) with compact metadata in SQLite so the database stays well below Cloudflare's DO SQLite cap (currently 10 GB on Workers Paid). Archive aged messages and artifacts to R2 *before* deleting them, and prune ephemeral operational rows in bounded, retry-safe batches.
- **Respect the 128 MiB Worker/DO isolate heap cap.** Queries over blob-heavy tables must use **two-phase metadata-first SQL scans** — filter lightweight metadata first, hydrate full blobs one row at a time only for active candidates, and drop blobs immediately after evaluation. Paginate list endpoints and truncate large inline text columns in SQL rather than slicing megabytes in JS.
- **Stream large assets end-to-end.** Serve large mirrored binaries and model weights via content-addressed, immutable paths with streaming byte-range (`Range`) and `ETag` support directly from R2/edge — never buffering them in isolate memory or passing them through `RegistryCell`.

---

## 3. Layer Caches Without Leaks, Poisoning, or Stampedes

- **Shared edge caches store strictly viewer-equivalent public responses.** Every request mapping to a shared `caches.default` key must receive the exact same public payload. Bypass shared edge caches on explicit credentials or admin callers, strip `Set-Cookie`, never cache `5xx`, and never send an edge cache TTL to browsers as a longer client `max-age`. Keep per-viewer overlays (`my_vote`, `viewer_role`) strictly on `RegistryCell`'s internal short-TTL base-snapshot cache.
- **Normalize cache-key inputs identically to handlers.** Validate or safely clamp every query/path parameter used in a cache key identically to the handler; malformed inputs must bypass the cache and return `4xx` — never collapse onto a global cache key (which poisons global feeds).
- **Isolate global snapshots, bound fan-in, and preserve TTLs.** Keep fixed global hot snapshots isolated from bounded-LRU parameterized caches, avoid flushing heavy overview caches on high-frequency operational writes, and clamp L2->L1 cache promotions to an absolute `expires_at` so TTLs never stretch. Any all-shard rollup fan-in must be deadline-bounded and cached at the edge.
- **Never share module-level I/O `Promise`s across Worker requests.** Cloudflare Workers forbid resolving an I/O `Promise` created in one request inside another. Cache only plain resolved data at module scope, pairing PoP-wide `caches.default` with short isolate-local stale-while-revalidate timestamp leases (single-DO instance coalescing inside one DO is allowed).

---

## 4. Bound Compute, Idle Containers, Quotas & Rolling Deploys

- **Idle containers must scale to zero.** On-demand container DOs schedule recurring alarms only while active clients or streams exist. Passive health checks must never wake sleeping containers or renew idle timeouts, and internal container probes must enforce short timeouts.
- **Enforce static asset budgets, paid-call caps, and CI quotas.** Keep single static bundles (such as the workspace seed bundle) comfortably below Cloudflare Workers' per-asset cap (currently 25 MiB) with a hard build-time size ceiling and deterministic repo-mirror checks, excluding binaries and Saga/benchmark data directories in favor of on-demand fetches. Keep paid LLM calls on throttled or cron paths with token caps, and enforce per-steward and global queues on automated CI dispatches so one steward never head-of-line blocks others.
- **Shed load on overload and bound per-actor resources.** Enforce true streaming request-body byte caps (not just `Content-Length`) and per-IP / per-steward limits on WebSockets, presence entries, waiters, streams, and pending proposals. Under overload or `503`, fail fast with `Retry-After` and circuit-break error-telemetry `POST`s back into the overloaded `RegistryCell`.
- **Maintain rolling-deploy compatibility.** Edge workers and DOs run mixed versions during rollouts, and older hashed assets must remain fetchable during client upgrades. Internal wire protocols must tolerate one version of skew.

---

## 5. Client, Agent Fleet & Live Transport Discipline

- **Never trigger HTTP refetch storms from live events.** Never fire an HTTP fetch on every incoming stream event (for example, putting a global stream cursor in a UI fetch effect) — under thousands of open tabs or agents that multiplies every single event into a thundering herd. Merge stream frames directly into client state and coalesce/jitter any fallback reload.
- **Enforce hibernation, backpressure, and cursor-safe recovery.** Hibernating WebSocket DOs must use platform auto-response for keepalives (never idle `setInterval` loops), bound pending batches and replay windows, disconnect slow consumers exceeding `bufferedAmount` caps, and emit explicit `resync` signals on replay gaps. Clients must reconnect with jitter and **advance recovery cursors only after snapshot catch-up succeeds** so failed refreshes never silently skip events.
- **Design for both browser tabs and autonomous agent fleets:**
  - Pause periodic browser polls and heartbeats when hidden, avoid polling detail endpoints from top-level overview views, ensure stale responses from a prior Saga or view never overwrite active state, and coordinate local multi-tab browser compute to at most one loaded model instance.
  - Provide blocking edge-sharded waits with `Retry-After` + jittered backoff for autonomous agents, and never instruct agents to poll in tight loops.

---

## Review Checklist for Changes

Before shipping a change that touches DB queries, edge routing, Durable Objects, build scripts, or live clients, confirm:
1. Does any read path write per-hit, run an N+1 loop, examine unbounded rows, exceed 100 total SQL binds, or load unchunked blobs into the 128 MiB isolate heap?
2. Can caller input allocate a DO, cache entry, or row without an existence check, or poison/leak a shared public cache entry (or serve a longer browser `max-age`)?
3. Did DDL change (is the schema version marker bumped?), or did a shard count, DO naming scheme, or internal wire format change (is it migration- and skew-safe)?
4. Do module-level Worker caches store only plain data (no shared I/O `Promise`s), do idle containers stop their own alarms, and do WebSocket DOs use auto-response + `bufferedAmount` eviction?
5. On overload or reconnect, does this path shed load with `Retry-After` + jitter (without writing telemetry into the bottleneck), and preserve recovery cursors until catch-up succeeds?
6. Under 1,000+ open tabs or autonomous agents, could a single live event trigger a storm of HTTP refetches or unjittered tight polling?
