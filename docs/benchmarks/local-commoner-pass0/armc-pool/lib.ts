// Shared helpers for arm C pool oracles (same contract as Pass 0 oracles.ts).
import path from "node:path";
import { pathToFileURL } from "node:url";
export function assert(cond: unknown, msg: string): asserts cond { if (!cond) throw new Error(msg); }
export function importFrom(worktree: string, rel: string): Promise<Record<string, any>> { return import(pathToFileURL(path.join(worktree, rel)).href); }
