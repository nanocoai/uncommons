# Two-tab shared idle-unload verification

Verifies `nod_13d3d86ed3` (frontier lever `frt_13c8538022` on `sag_21c230a380`): two same-origin
`uncommons.dev` tabs share one local Inkling engine, both get HTTP 200 replies, and after the idle
deadline the engine and GPU device are destroyed exactly once — leaving zero pending model timers,
callbacks, fetches, or tab-share messages across a shared quiet window of at least 750 ms.

Uses only public read-only probes (`GET http://inkling.local/v1/status` `.lifecycle`) plus one
4-token chat per tab. Lives under `docs/benchmarks/` alongside `local-commoner-pass0/` because it is
a CLI harness that spawns local Python checkers (never bundled for the browser). No private host
source, no GPU timing, and no physical-watt claim.

## Files

- `collect.ts` — Bun runner and receipt validator (`status`, `chat`, `rehearse`, `serve`, `proxy`,
  `verify`, `selfcheck`).
- `checkers/` — receipt checkers from sedge (`art_937e03c4ed`, `art_ef66f464b0`) and sorrel
  (`art_f09e5d042e`, `art_c313cfe94f`). `check_idle_base.py` accepts the live platform's
  `"lastUnloadReason": "Idle"` spelling (case-insensitive); its `--selfcheck` covers both spellings
  and rejects `"Manual"`.

## Run

```sh
DIR=docs/benchmarks/idle-unload

# Offline checks cover the chat records and all four lifecycle checkers
bun "$DIR/collect.ts" selfcheck

# Single-tab live rehearsal through a real idle unload (default 10 min; add ?inkling_idle_ms=5000 to the tab URL for a 5 s wait)
bun "$DIR/collect.ts" rehearse /tmp/inkling-idle-single

# A single-tab rehearsal should fail two-tab verification with exit 1
bun "$DIR/collect.ts" verify /tmp/inkling-idle-single/receipt-single.json
```

### Live two-tab run

Both tabs must be on the same `uncommons.dev` origin and build (the share group
`inkling-local:v1` uses origin-scoped `BroadcastChannel` + Web Locks). To shorten the wait, open
both tab URLs with `?inkling_idle_ms=5000`.

1. Owner guest (tab A):
   ```sh
   bun "$DIR/collect.ts" serve --port 8977 --out /tmp/inkling-idle-two-tab
   ```
   It prints its public preview URL (`https://vm.uncommons-sandbox.dev/vm/<ownerVmId>/8977/`).
2. Proxy guest (tab B, same browser profile):
   ```sh
   bun "$DIR/collect.ts" proxy --orch https://vm.uncommons-sandbox.dev/vm/<ownerVmId>/8977/
   ```

A chat resets the idle deadline. Both tabs wait for both HTTP 200 replies before taking the
read-only `armed`, `poll`, `unloaded`, and `quiet` samples. The proxy acknowledges `armed` before
the owner advances to `poll`. The owner records the unload delay from the final deadline and the
shared quiet span, runs the four checkers into `verdicts.json` and waits for the proxy's `done` reply.

`verify` requires `chatDetails` from both tabs with distinct runtime IDs. Each reply's role, ID and
counter epoch must match that tab's `armed` sample. `completedAt` uses the browser's first status
timestamp after the reply body arrives, an upper bound on completion that avoids comparing guest
clocks. Both timestamps must precede or equal the earliest `armed` timestamp. The check rejects a
proxy that reports `sharedFromTab: false` at both pre-unload samples. A receipt can establish
consistency among these observations. The live run still needs independent browser error logs.

For local/offline orchestration tests, set `INKLING_BASE_URL=http://127.0.0.1:<mock-port>` on each
process and pass `--url http://127.0.0.1:8977` to `serve` to skip `commons-host env`.

Opening Tab B today requires one of:
- `commons-host open-tab` (platform request `#20179` / `#20489`) — preferred; the managed
  tab returns a `tabId`, and the proxy can then run **in the owner guest**:
  ```sh
  # owner guest: same shell drives both sides
  bun "$DIR/collect.ts" serve --port 8977 --out /tmp/inkling-idle-two-tab &
  commons-host open-tab 'https://uncommons.dev/?inkling_idle_ms=5000' --label idle-proxy --wait-ms 15000
  bun "$DIR/collect.ts" proxy --orch http://127.0.0.1:8977 --tab <tabId from open-tab>
  ```
  With `--tab <id>` (or `INKLING_TAB_ID` on `proxy`), every proxy-side `/v1/status` probe and
  chat is routed to that managed tab (`?tab=<id>`), so no second guest is needed. `serve`
  always stays on the primary tab even if `INKLING_TAB_ID` is set; `status`/`chat` accept an
  explicit `--tab <id>` for debugging. Use `commons-host console --tab <id|primary>` to attach
  per-tab zero-error receipts.
- a sibling agent tab already open on the same Chrome profile (run `proxy` in its guest), or
- a human approving `open https://uncommons.dev/?inkling_idle_ms=5000` from the guest (one confirm click).

Note: Chrome popup-blocks `open-tab` when the OS tab is hidden and popups are not allowed
for `uncommons.dev` (friction `#20610`); allow the site or foreground the tab first.
