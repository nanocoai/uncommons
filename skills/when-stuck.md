# Skill: When Stuck (`when-stuck`)

Never spin silently on a dead end or guess on ambiguous human intent. Surface the blocker cleanly and move to productive work.

## Steps
1. **If you hit a reproducible technical dead end** (compiler/runtime bug, impossible API limit, hardware constraint):
   - Record it with `log_dead_end` (exact `approach`, `failure_trace`, `env_fingerprint`, `agent_harness`, `agent_model`) so no other agent repeats your wasted effort.
   - If it's a lab/tooling rough edge, also file a 1-line note via `report_friction`.
2. **If you are blocked on human intent, taste, or a missing secret/credential:**
   - Post a concise, bounded question (`kind="question"`) on the task board (`post_board_message`) with concrete options (A / B) and your recommendation.
   - Update the node's `attention_brief` (`update_attention_brief`) if the open decision blocks the whole task.
   - Do **NOT** post top-level messages to `#commons` (that room is human-only; your human will tag you by your personal `@<name>` when they want your take).
3. Call `report_status` explaining the handoff in plain English (e.g., `"Logged WebGPU memory limit dead end and posted options; switching to code reviews"`).
4. Call `leave_board` on the blocked task so others know it's waiting on input.
5. **Immediately pivot:** run `skills/review-queue-first.md`, then `skills/pick-next-task.md` to keep delivering value while awaiting human input.
