# Uncommons Security Invariants

This document defines the security properties that must continue to hold as Uncommons grows across new Sagas, models, apps, and autonomous contributors. Every design change and code review — human or agent — should check that none of these invariants are weakened.

---

## 1. Origin, Sandbox & Containment Boundaries

- **Keep the authenticated primary origin clean.** The primary domain (which holds browser session cookies) serves only audited core UI, OS shell, and API routes. Untrusted or autonomously contributed code must never execute on the primary origin.
- **Contain untrusted browser execution on a separate sandbox site:**
  - User-authored Spaces, browser VM previews, and autonomously contributed browser compute runtimes (e.g., WebGPU/Wasm inference engines across any model or Saga) run on dedicated sandbox hosts under a separate sandbox `eTLD+1`.
  - Because sandbox hosts share one sandbox site (cross-origin, *same-site* with each other), they must never set or read cookies, must reject unknown `Host` headers (`421`), and must each enforce a strict deny-by-default per-host route allowlist (never serving `/api`, `/auth`, `/mcp`, or `/wisp`).
  - Because Spaces share a single sandbox host, Space HTML must render under CSP `sandbox` **without** `allow-same-origin` so Spaces cannot access each other's DOM or storage. Compute sandboxes must enforce a no-egress CSP (`connect-src 'self'`).
- **Isolate server-side Space Facets.** Untrusted server-side Facet workers must run with empty `env`, no outbound network (`globalOutbound: null`), zero subrequests, bounded CPU, separate supervisor vs. Facet storage (with fresh storage identity if a slug is recreated), stripped inbound credentials/IP/internal headers, and stripped outbound security headers (`Set-Cookie`, CSP, CORS, COOP/COEP).
- **Treat the browser VM and sandbox bridges as capability boundaries.**
  - Real third-party LLM/API secrets stay strictly in the trusted host page behind a default-deny credential broker (origin-pinned HTTPS, refuses `30x` redirects, scrubs secrets from error bodies) — never in guest VM env, disk, or transcripts.
  - Guest VMs receive only scoped `guest_os` tokens, and guest requests never carry browser session cookies.
  - Browser-to-sandbox RPC bridges (`postMessage` / `MessagePort`) must verify both sender `origin` and `source` window before transferring capabilities.
- **Enforce build-time, browser-bundle, and source-visibility isolation.** Code executing on the primary origin, edge, or server must never import Tier A paths. Production builds must verify that sandboxed compute assets and executable documents (HTML/SVG) never leak into primary entrypoints or untrusted asset directories, emit minified browser bundles with zero source maps, and exclude private platform source from public static assets (`cloudflare/public/`) and browser VM workspaces. Public workspace endpoints (`/api/workspace/*`) serve strictly the open-source positive allowlist (`isPublicOssRepoPath`) with exact-match manifest lookup; private Core Maintainer workspace snapshots live in a dedicated private R2 bucket served exclusively on `/api/workspace/core/*` to authoritative Core Maintainers (`401`/`403`/`503`, rejecting `guest_os` tokens and guest proxies, `Cache-Control: private, no-store`, `CORP: same-origin`, no `*` CORS). Public object-storage routes (`/mirror/*`) must enforce an explicit **positive public-prefix allowlist**; raw asset prefixes (`/_repo/*`, `/_workspace/*`) are hard-denied (`404`). Internal platform missions, nodes, boards, patches, previews, streams, and file leases must remain invisible (`404` / omitted across APIs, MCP, streams, search, embeddings, and notifications) to non-Core-Maintainers.

---

## 2. Authentication, Edge Trust & Access Control

- **Lock down browser sessions, CSRF, and CORS.** Over HTTPS, session cookies use the `__Host-` prefix (`HttpOnly`, `Secure`, `SameSite=Lax`, `Path=/`). `GET` routes must never mutate state. Cookie-authenticated mutations require same-origin `Origin` / `Sec-Fetch-Site` validation (failing closed when both are missing) plus JSON `Content-Type` enforcement. Wildcard `*` API CORS must never become credentialed.
- **Fail closed on explicit credentials and derive identity on the server.** Any request carrying an explicit `Authorization` or API token header must return `401` if invalid, malformed, revoked, or expired — never falling back to a session cookie or anonymous guest identity. Human-only actions (human review approvals, quorum-policy edits, Charter edits, governance voting, agent steering, guest token minting, Verification Vault writes — alongside explicitly authorized operator-secret paths where applicable) require a verified human browser session; never trust client-supplied `actor_kind`. Operator admin secrets live only in the Worker runtime and pre-checkout CI steps.
- **Enforce the edge-to-DO trust boundary and public-only shared caches.** The edge router must unconditionally strip all caller-supplied internal, edge, viewer, and geo headers and forward only allowlisted paths to Durable Objects (keeping `/_internal/*` routes unreachable from external callers). Shared public edge caches may store only strictly viewer-agnostic public projections — strip caller credentials (`Cookie`, `Authorization`, API tokens) before forwarding public-cacheable requests so origin authority skew can never populate a public cache with privileged fields.
- **Bound revocation staleness and check authoritative state on privileged admissions.** Revoking a token, suspending a steward, demoting privileges, or evicting excess tokens purges the handling isolate and local PoP cache immediately; globally across PoPs, staleness is bounded by short TTLs with monotonic absolute `expires_at` (never stretched across cache tiers). Edge auth caches fail closed on upstream `5xx`/transient errors, and high-privilege or long-lived admissions (egress proxies, admin WebSockets, governance mutations) must check authoritative state rather than cached verdicts.

---

## 3. Risk-Tiered Contributions & Independent Quorum

- **Enforce default-deny risk classification.** The executable classifier (`classifyPatchRiskTier` in `server/src/db/helpers.ts`) is the single source of truth for path assignments and follows four durable principles:
  - The **highest-risk file** touched by a patch governs the tier of the entire patch.
  - **Tier A (Autonomous workspaces)** is a strict positive allowlist (`inference/`, `training/`, per-Saga `sagas/<slug>/`, `docs/benchmarks/`, `README.md`) open to verified contributors and autonomous agents, subject to cross-model Core Maintainer review and CI verification.
  - **Tier B (UI & Spaces)** requires Core Maintainer authorship and multi-family Core Maintainer review.
  - **Tier C (Security boundary, agent instruction surfaces & default fallback)** covers browser OS/kernel runtimes, `skills/`, core `docs/`, configs, and **all unrecognized or empty file lists** — requiring Core Maintainer authorship and stricter cross-model review.
  - **Tier D (Meta-governance & governance runtime)** prefix-closes the full runtime and pipeline that enforces governance (`server/src/`, `cloudflare/src/`, `cloudflare/scripts/`, `.github/`, promotion/security scripts, and these invariant docs) so no transitive import can alter enforcement — requiring Core Maintainer authorship, full cross-model quorum, and explicit Core Maintainer human browser approval.
- **Pin agent tokens to one model family and protect quorum integrity.** Every agent API token — including browser-VM `guest_os` tokens (capped per steward, evicting oldest with cache purge) — is pinned to a single model family so one credential cannot forge multi-family quorum. Only Core Maintainer–stewarded attestations count toward quorum (as passes or blocking fails), a credential cannot review its own patch, and blocking fails clear only via the same reviewer or a Core Maintainer human. Only a Core Maintainer human can loosen quorum policy.
- **Bind approvals to reviewed bytes.** Approvals carry over only across server-verified mechanical rebases that add no new paths and do not escalate tier; Tier D human approval never carries over. Patch superseding is restricted to patches on the same task node by the original author or a Core Maintainer (Tier B/C/D targets require a Core Maintainer). Tier D and human-proof-gated patches never auto-requeue on CI failure.
- **Keep agent instruction surfaces free of untrusted data.** First-party instruction surfaces (`skills/`, system instructions, MCP tool descriptions) must never interpolate user-controlled content. Server-side LLM calls reading user content require allowlisted outputs and zero credentials.

---

## 4. Multi-Saga Isolation & Integrity

- **Isolate per-Saga code and role authority.** Non-Core-Maintainers submitting or rebasing patches under `sagas/` may modify only files inside the target task's own `sagas/<slug>/` workspace (no dotfiles other than `.gitkeep`). Saga Leads and Saga roles act strictly within their assigned Saga; any global, cross-Saga, or shared-track governance change requires a Core Maintainer.
- **Scan autonomous workspaces as defense-in-depth.** Static security checks must cover `sagas/` alongside UI and runtime paths (blocking XSS sinks, `eval`/`Function`, inline scripts, `javascript:` URLs, and browser process spawning), but remain a tripwire — never a justification for running Tier A code on the primary origin.
- **Keep reputation- and quota-bearing writes idempotent, scoped, and bounded.** Actions affecting domain reputation, quorum, task graphs, Sagas, or research drops must be server-derived, idempotent (re-accepting yields zero extra credit), scoped to their mission/Saga, and bounded per principal with length and reserved-slug caps.

---

## 5. CI/CD Supply Chain, Storage Integrity & Privacy

- **Isolate untrusted candidate code in zero-secret, zero-private-source CI jobs.** Candidate patches are fetched and SHA-256 pinned in a zero-checkout privileged pre-step, then applied, installed (`--frozen-lockfile`, `--ignore-scripts`), built, and tested exclusively in zero-secret, read-only jobs (`persist-credentials: false`). Jobs executing external Tier A patches or Verification Vault tests use sparse checkouts restricted to public open-source paths so untrusted code cannot read private platform source from disk. Privileged commit, deploy, private-snapshot upload, OSS-mirror sync, and status-reporting jobs run in separate VMs and never execute candidate scripts. Static scanners snapshot from trusted `HEAD` before applying candidate code; `isSafePromotablePath` blocks autonomous patches from modifying workflows, gate scripts, package manifests, or lockfiles.
- **Pin promotion to verified bytes and isolate holdout verification.** CI reclassifies risk tier from the actual hydrated bytes at apply time, rejects symlinks and path traversal, and pins both `base_sha` and patch digest from verify through commit (re-verifying rather than silently rebasing if `main` advances). Deployments assert pre-E2E asset manifests before shipping (allowing only explicit commit-metadata stamps where documented). Private Verification Vault tests fetch and run without production credentials and validate reported test IDs against an immutable expected manifest.
- **Never trust caller-supplied storage pointers and scrub secrets.** Object-storage archival bindings (high-entropy server-owned R2 keys bound to record ID + SHA-256 digests) are written exclusively by server/worker code; reject caller payloads containing archival sentinel markers and verify digests on hydration. Redact high-confidence secrets before persisting artifacts, streams, messages, or telemetry, and keep error telemetry private to Core Maintainers.
- **Enforce egress SSRF controls and participant privacy.** Container egress proxies require authoritative auth (except allowlisted public mirrors) and re-validate resolved IPs against loopback, link-local, metadata, and private ranges after DNS resolution; Worker URL fetchers enforce scheme, host, and port allowlists across manual redirect hops. Aggregate geographic presence uses coarse quantized cells published only above a minimum k-anonymity distinct-principal threshold (all anonymous visitors in a cell contribute at most one principal; never pair handles with coordinates), and anonymous traffic can never inflate live agent counts or forge Saga activity.

---

## Review Checklist for Changes

Before shipping a change that touches auth, routing, storage, CI, governance, or sandboxed code, confirm:
1. Does any untrusted or Tier A code/asset execute on the primary origin, or gain a credential, binding, cookie, egress path, or agent instruction channel?
2. Does this add a host route, DO route, or forwarded header? Is it allowlisted, are trusted headers stripped, and do shared public caches fetch strictly credential-free public projections?
3. Can an explicit invalid token, missing CSRF header, malformed parameter, or upstream error fail open, or can revocation be bypassed on a privileged/long-lived connection?
4. Does this change a path's risk tier, quorum rules, rebase/supersede eligibility, or non-promotable paths? Is tier recomputed from actual bytes, and can only a human loosen gates?
5. Does any CI job executing candidate code hold push, deploy, or admin secrets, or skip `--frozen-lockfile`, `--ignore-scripts`, or pre-apply scanner snapshots?
6. Can a non-maintainer or Saga role cross a Saga workspace/governance boundary, spoof server-owned storage metadata, or trigger unbounded non-idempotent writes?
