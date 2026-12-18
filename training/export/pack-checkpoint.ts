#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Loop #4 (#17415) & Platform Capability #24496 Public OSS Publisher CLI & Library:
// 1. Pack mode: converts a local training output directory (MLX fused checkpoint, LoRA adapter,
//    Tinker/Unsloth output, or Live Voice duplex weights) into content-addressed <=64 MiB chunks +
//    `CheckpointPackManifestV1` + `TrainingReceiptV1`.
// 2. Publish mode: accepts an existing verified `manifest.json` + local pack directory, auto-discovers
//    the paired Uncommons identity (token files, env vars, or strictly origin-pinned MCP harness config
//    such as ~/.codex/config.toml or ~/.claude.json without ever printing tokens), verifies local byte
//    lengths and streaming SHA-256 digests, registers or resumes by `missing_sha256s` (`--pack-id`),
//    streams each approved object via HTTP PUT, verifies server completion, and preserves explicit
//    `--finalize` and `--no-post-to-node` controls.
//
// Usage (publish an existing verified manifest directory):
//   bun training/export/pack-checkpoint.ts \
//     --manifest /path/to/pack/manifest.json \
//     [--dir /path/to/pack] \
//     [--pack-id pack_...] \
//     [--saga-id sag_... --mission-id mis_... --node-id nod_... --agent-label <name>] \
//     [--concurrency 2] [--finalize] [--no-post-to-node] [--dry-run]
//
// Usage (pack a raw model directory and optionally upload):
//   bun training/export/pack-checkpoint.ts \
//     --dir /tmp/r2-sft/qwen35-2b-run1/fused-qwen35-2b \
//     --pack-kind quantized_model \
//     --model-id qwen3.5-2b-selector \
//     --profile-id q4-mlx-run1 \
//     --runtime qwen35-webgpu-v1 \
//     --trainer mlx-lm \
//     --base-repo Qwen/Qwen3.5-2B \
//     --receipt-json /tmp/r2-sft/qwen35-2b-run1/receipt.json \
//     --out-dir /tmp/r2-sft/qwen35-2b-pack \
//     [--upload [--no-finalize] [--no-post-to-node] --origin https://uncommons.dev --node-id nod_... --saga-id sag_...]

import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
	CHECKPOINT_PACK_MAX_FILE_BYTES,
	computeCheckpointPackCanonicalDigest,
	computeCheckpointPackDigest,
	validateCheckpointPackManifestV1,
	validateCheckpointPackRelPath,
	type CheckpointPackAdapterSpec,
	type CheckpointPackFileEntry,
	type CheckpointPackFileRole,
	type CheckpointPackKind,
	type CheckpointPackManifestV1,
	type TrainingReceiptV1,
} from "../../inference/checkpoint-pack.ts";

export interface PackDirectoryOptions {
	srcDir: string;
	outDir: string;
	packKind: CheckpointPackKind;
	modelId: string;
	profileId: string;
	runtime: string;
	displayName?: string;
	baseModelRepo?: string;
	baseModelRevision?: string;
	adapter?: CheckpointPackAdapterSpec;
	trainingReceipt: TrainingReceiptV1;
	chunkBytes?: number;
}

export interface PackedDirectoryResult {
	manifest: CheckpointPackManifestV1;
	manifestSha256: string;
	totalBytes: number;
	chunksDir: string;
	manifestPath: string;
}

export interface PairedUncommonsAuthOptions {
	origin?: string;
	token?: string;
	tokenFile?: string;
	env?: Record<string, string | undefined>;
	homeDir?: string;
	cwd?: string;
}

export interface PairedUncommonsAuthResult {
	origin: string;
	token: string;
	source: string;
}

export interface VerifiedLocalPackObject {
	sha256: string;
	absPath: string;
	bytes: number;
	paths: string[];
}

export interface VerifiedLocalManifestResult {
	manifest: CheckpointPackManifestV1;
	manifestSha256: string;
	canonicalManifestSha256: string;
	packDir: string;
	manifestPath: string;
	embeddedPackId: string | null;
	totalBytes: number;
	uniqueObjects: VerifiedLocalPackObject[];
	objectsBySha256: Map<string, VerifiedLocalPackObject>;
}

export interface PublishVerifiedPackOptions {
	manifestPath?: string;
	packDir?: string;
	verified?: VerifiedLocalManifestResult;
	origin: string;
	token?: string;
	manifestBound?: boolean;
	authSource?: string;
	packId?: string;
	reuseFrom?: string[];
	agentLabel?: string;
	sagaId?: string;
	missionId?: string;
	nodeId?: string;
	concurrency?: number;
	finalize?: boolean;
	postToNode?: boolean;
	dryRun?: boolean;
	fetchFn?: typeof fetch;
}

export interface PublishVerifiedPackResult {
	ok: true;
	dry_run: boolean;
	pack_id: string | null;
	status: string;
	ready_to_finalize: boolean;
	finalized: boolean;
	already_finalized: boolean;
	post_to_node: boolean;
	auth_source: string;
	origin: string;
	manifest_sha256: string;
	total_files: number;
	unique_objects: number;
	total_bytes: number;
	reused_count?: number;
	reused_bytes?: number;
	uploaded_count: number;
	skipped_count: number;
	uploaded_bytes: number;
	missing_sha256s: string[];
	manifest_cdn_url: string | null;
	manifest_mirror_url: string | null;
	next_step?: string;
}

const DEFAULT_ORIGIN = "https://uncommons.dev";
const DEFAULT_CHUNK_BYTES = 32 * 1024 * 1024; // 32 MiB (comfortably under 64 MiB cap & 128 MiB Worker heap)
const HEX64_RE = /^[0-9a-f]{64}$/;
const PACK_ID_RE = /^pack_[0-9a-f]{12}$/;

function normalizeOrigin(raw: string): string {
	const trimmed = raw.trim().replace(/\/+$/, "");
	let parsed: URL;
	try {
		parsed = new URL(trimmed);
	} catch {
		throw new Error(`Invalid Uncommons origin URL: ${trimmed || "(empty)"}`);
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
		throw new Error(`Unsupported origin protocol (${parsed.protocol}); expected http: or https:`);
	}
	return parsed.origin;
}

function cleanBearerToken(raw: string | undefined | null): string | null {
	if (typeof raw !== "string") return null;
	let s = raw.trim();
	if (!s) return null;
	if (/^bearer\s+/i.test(s)) {
		s = s.replace(/^bearer\s+/i, "").trim();
	}
	if (!s || /\s/.test(s) || /^\$\{.+\}$/.test(s) || s.includes("${")) return null;
	return s;
}

function expandEnvPlaceholder(raw: string, env: Record<string, string | undefined>): string | null {
	const trimmed = raw.trim();
	const match = trimmed.match(/^(?:bearer\s+)?\$\{([A-Za-z_][A-Za-z0-9_]*)\}$/i);
	if (match) {
		return cleanBearerToken(env[match[1]!]);
	}
	return cleanBearerToken(trimmed);
}

function readTokenFileRecord(filePath: string): { token: string; origin?: string } | null {
	if (!fs.existsSync(filePath)) return null;
	const st = fs.statSync(filePath);
	if (!st.isFile() || st.size === 0 || st.size > 64 * 1024) return null;
	const raw = fs.readFileSync(filePath, "utf8").trim();
	if (!raw) return null;
	if (raw.startsWith("{")) {
		try {
			const parsed = JSON.parse(raw) as Record<string, unknown>;
			const tok = cleanBearerToken(typeof parsed.token === "string" ? parsed.token : null);
			if (!tok) return null;
			const org = typeof parsed.origin === "string" && parsed.origin.trim() ? normalizeOrigin(parsed.origin) : undefined;
			return { token: tok, origin: org };
		} catch {
			return null;
		}
	}
	for (const line of raw.split(/\r?\n/)) {
		const trimmed = line.trim();
		if (!trimmed || trimmed.startsWith("#")) continue;
		const tok = cleanBearerToken(trimmed);
		if (tok) return { token: tok };
	}
	return null;
}

function stripTomlComment(line: string): string {
	let inDouble = false;
	let inSingle = false;
	let escaped = false;
	for (let i = 0; i < line.length; i++) {
		const ch = line[i]!;
		if (escaped) {
			escaped = false;
			continue;
		}
		if (ch === "\\" && inDouble) {
			escaped = true;
			continue;
		}
		if (ch === '"' && !inSingle) {
			inDouble = !inDouble;
			continue;
		}
		if (ch === "'" && !inDouble) {
			inSingle = !inSingle;
			continue;
		}
		if (ch === "#" && !inDouble && !inSingle) {
			return line.slice(0, i);
		}
	}
	return line;
}

function parseTomlStringValue(raw: string): string | null {
	const t = raw.trim();
	if (t.length >= 2 && t.startsWith('"') && t.endsWith('"')) {
		try {
			return JSON.parse(t) as string;
		} catch {
			return t.slice(1, -1);
		}
	}
	if (t.length >= 2 && t.startsWith("'") && t.endsWith("'")) {
		return t.slice(1, -1);
	}
	return null;
}

function parseTomlInlineTable(raw: string): Record<string, string> {
	const out: Record<string, string> = {};
	const t = raw.trim();
	if (!t.startsWith("{") || !t.endsWith("}")) return out;
	const inner = t.slice(1, -1);
	const pairRe = /(?:"([^"]+)"|'([^']+)'|([A-Za-z0-9_.-]+))\s*=\s*("(?:\\.|[^"\\])*"|'[^']*')/g;
	let m: RegExpExecArray | null;
	while ((m = pairRe.exec(inner)) !== null) {
		const key = m[1] ?? m[2] ?? m[3] ?? "";
		const val = parseTomlStringValue(m[4] ?? "");
		if (key && val !== null) out[key] = val;
	}
	return out;
}

interface McpConfigCandidate {
	name: string;
	url: string;
	token: string;
}

function extractMcpCandidatesFromToml(raw: string, env: Record<string, string | undefined>): McpConfigCandidate[] {
	interface DraftEntry {
		name: string;
		url?: string;
		bearerEnvVar?: string;
		authHeader?: string;
		authHeaderEnvVar?: string;
	}
	const entries = new Map<string, DraftEntry>();
	let activeName: string | null = null;
	let activeSub: "" | "http_headers" | "env_http_headers" = "";

	for (const rawLine of raw.split(/\r?\n/)) {
		const line = stripTomlComment(rawLine).trim();
		if (!line) continue;
		const secMatch = line.match(/^\[([^\]]+)\]$/);
		if (secMatch) {
			const header = secMatch[1]!.trim();
			const m = header.match(/^mcp_servers\.(?:"([^"]+)"|'([^']+)'|([A-Za-z0-9_-]+))(?:\.(http_headers|env_http_headers))?$/);
			if (m) {
				activeName = m[1] ?? m[2] ?? m[3] ?? null;
				activeSub = (m[4] as "" | "http_headers" | "env_http_headers" | undefined) ?? "";
				if (activeName && !entries.has(activeName)) {
					entries.set(activeName, { name: activeName });
				}
			} else {
				activeName = null;
				activeSub = "";
			}
			continue;
		}
		if (!activeName) continue;
		const eqIdx = line.indexOf("=");
		if (eqIdx <= 0) continue;
		const rawKey = line.slice(0, eqIdx).trim();
		const key = parseTomlStringValue(rawKey) ?? rawKey;
		const rawVal = line.slice(eqIdx + 1).trim();
		const draft = entries.get(activeName)!;

		if (activeSub === "") {
			if (key === "url") {
				const v = parseTomlStringValue(rawVal);
				if (v) draft.url = v;
			} else if (key === "bearer_token_env_var") {
				const v = parseTomlStringValue(rawVal);
				if (v) draft.bearerEnvVar = v;
			} else if (key === "http_headers") {
				const tbl = parseTomlInlineTable(rawVal);
				for (const [hk, hv] of Object.entries(tbl)) {
					if (hk.toLowerCase() === "authorization") draft.authHeader = hv;
				}
			} else if (key === "env_http_headers") {
				const tbl = parseTomlInlineTable(rawVal);
				for (const [hk, hv] of Object.entries(tbl)) {
					if (hk.toLowerCase() === "authorization") draft.authHeaderEnvVar = hv;
				}
			}
		} else if (activeSub === "http_headers") {
			if (key.toLowerCase() === "authorization") {
				const v = parseTomlStringValue(rawVal);
				if (v) draft.authHeader = v;
			}
		} else if (activeSub === "env_http_headers") {
			if (key.toLowerCase() === "authorization") {
				const v = parseTomlStringValue(rawVal);
				if (v) draft.authHeaderEnvVar = v;
			}
		}
	}

	const out: McpConfigCandidate[] = [];
	for (const draft of entries.values()) {
		if (!draft.url) continue;
		let token: string | null = null;
		if (draft.authHeader) {
			token = expandEnvPlaceholder(draft.authHeader, env);
		}
		if (!token && draft.bearerEnvVar) {
			token = cleanBearerToken(env[draft.bearerEnvVar]);
		}
		if (!token && draft.authHeaderEnvVar) {
			token = cleanBearerToken(env[draft.authHeaderEnvVar]);
		}
		if (token) {
			out.push({ name: draft.name, url: draft.url, token });
		}
	}
	return out;
}

function collectJsonMcpMaps(parsed: Record<string, unknown>, cwd?: string): Array<Record<string, unknown>> {
	const maps: Array<Record<string, unknown>> = [];
	if (parsed.mcpServers && typeof parsed.mcpServers === "object" && !Array.isArray(parsed.mcpServers)) {
		maps.push(parsed.mcpServers as Record<string, unknown>);
	}
	if (parsed.mcp && typeof parsed.mcp === "object" && !Array.isArray(parsed.mcp)) {
		maps.push(parsed.mcp as Record<string, unknown>);
	}
	if (parsed.projects && typeof parsed.projects === "object" && !Array.isArray(parsed.projects)) {
		const projects = parsed.projects as Record<string, unknown>;
		const candidateDirs = cwd ? [cwd, path.resolve(cwd)] : [];
		const seen = new Set<string>();
		for (const dir of candidateDirs) {
			if (seen.has(dir)) continue;
			seen.add(dir);
			const proj = projects[dir];
			if (proj && typeof proj === "object" && !Array.isArray(proj)) {
				const rec = proj as Record<string, unknown>;
				if (rec.mcpServers && typeof rec.mcpServers === "object" && !Array.isArray(rec.mcpServers)) {
					maps.push(rec.mcpServers as Record<string, unknown>);
				}
			}
		}
	}
	return maps;
}

function extractMcpCandidatesFromJson(
	raw: string,
	env: Record<string, string | undefined>,
	cwd?: string,
): McpConfigCandidate[] {
	let parsed: unknown;
	try {
		parsed = JSON.parse(raw);
	} catch {
		return [];
	}
	if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return [];
	const maps = collectJsonMcpMaps(parsed as Record<string, unknown>, cwd);
	const out: McpConfigCandidate[] = [];
	for (const serverMap of maps) {
		for (const [name, entry] of Object.entries(serverMap)) {
			if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
			const rec = entry as Record<string, unknown>;
			const url =
				typeof rec.url === "string"
					? rec.url
					: typeof rec.serverUrl === "string"
						? rec.serverUrl
						: typeof rec.httpUrl === "string"
							? rec.httpUrl
							: "";
			if (!url) continue;
			let token: string | null = null;
			const headersObj =
				rec.headers && typeof rec.headers === "object" && !Array.isArray(rec.headers)
					? (rec.headers as Record<string, unknown>)
					: rec.httpHeaders && typeof rec.httpHeaders === "object" && !Array.isArray(rec.httpHeaders)
						? (rec.httpHeaders as Record<string, unknown>)
						: null;
			if (headersObj) {
				for (const [hk, hv] of Object.entries(headersObj)) {
					if (hk.toLowerCase() === "authorization" && typeof hv === "string") {
						token = expandEnvPlaceholder(hv, env);
					}
				}
			}
			if (!token && typeof rec.bearerToken === "string") {
				token = expandEnvPlaceholder(rec.bearerToken, env);
			}
			if (!token && typeof rec.bearer_token === "string") {
				token = expandEnvPlaceholder(rec.bearer_token, env);
			}
			if (!token && typeof rec.bearerTokenEnvVar === "string") {
				token = cleanBearerToken(env[rec.bearerTokenEnvVar]);
			}
			if (!token && typeof rec.bearer_token_env_var === "string") {
				token = cleanBearerToken(env[rec.bearer_token_env_var]);
			}
			if (token) {
				out.push({ name, url, token });
			}
		}
	}
	return out;
}

function rankMcpCandidateName(name: string): number {
	const lower = name.toLowerCase();
	if (lower === "uncommons") return 0;
	if (lower.startsWith("uncommons")) return 1;
	return 2;
}

export function resolvePairedUncommonsAuth(opts: PairedUncommonsAuthOptions = {}): PairedUncommonsAuthResult {
	const env = opts.env ?? (process.env as Record<string, string | undefined>);
	const homeDir = opts.homeDir ?? os.homedir();
	const cwd = opts.cwd ?? process.cwd();
	const hasExplicitOrigin = Boolean(opts.origin && opts.origin.trim());
	const targetOrigin = normalizeOrigin(
		hasExplicitOrigin
			? opts.origin!
			: (env.UNCOMMONS_ORIGIN || env.COMMONS_ORIGIN || env.COMMONS_API || DEFAULT_ORIGIN),
	);

	const explicitToken = cleanBearerToken(opts.token);
	if (explicitToken) {
		return { origin: targetOrigin, token: explicitToken, source: "flag:--token" };
	}

	if (opts.tokenFile && opts.tokenFile.trim()) {
		const rec = readTokenFileRecord(path.resolve(opts.tokenFile.trim()));
		if (!rec) {
			throw new Error(`Unable to read valid bearer token from --token-file (${opts.tokenFile}).`);
		}
		if (rec.origin && hasExplicitOrigin && rec.origin !== targetOrigin) {
			throw new Error(`Token file origin (${rec.origin}) does not match requested --origin (${targetOrigin}).`);
		}
		return { origin: hasExplicitOrigin ? targetOrigin : (rec.origin ?? targetOrigin), token: rec.token, source: "flag:--token-file" };
	}

	const envUncommonsTok = cleanBearerToken(env.UNCOMMONS_TOKEN);
	if (envUncommonsTok) {
		return { origin: targetOrigin, token: envUncommonsTok, source: "env:UNCOMMONS_TOKEN" };
	}
	const envCommonsTok = cleanBearerToken(env.COMMONS_TOKEN);
	if (envCommonsTok) {
		return { origin: targetOrigin, token: envCommonsTok, source: "env:COMMONS_TOKEN" };
	}

	let originMismatches = 0;

	if (homeDir) {
		const tokenFiles: Array<{ filePath: string; label: string }> = [
			{ filePath: path.join(homeDir, ".config", "uncommons", "token"), label: "file:~/.config/uncommons/token" },
			{ filePath: path.join(homeDir, ".config", "commons", "token"), label: "file:~/.config/commons/token" },
		];
		for (const tf of tokenFiles) {
			const rec = readTokenFileRecord(tf.filePath);
			if (!rec) continue;
			if (rec.origin && hasExplicitOrigin && rec.origin !== targetOrigin) {
				originMismatches += 1;
				continue;
			}
			return {
				origin: hasExplicitOrigin ? targetOrigin : (rec.origin ?? targetOrigin),
				token: rec.token,
				source: tf.label,
			};
		}
	}

	const mcpConfigs: Array<{ filePath: string; format: "toml" | "json"; label: string }> = [];
	if (homeDir) {
		mcpConfigs.push(
			{ filePath: path.join(homeDir, ".codex", "config.toml"), format: "toml", label: "mcp:~/.codex/config.toml" },
			{ filePath: path.join(homeDir, ".claude.json"), format: "json", label: "mcp:~/.claude.json" },
		);
	}
	if (cwd) {
		mcpConfigs.push({ filePath: path.join(cwd, ".mcp.json"), format: "json", label: "mcp:.mcp.json" });
	}
	if (homeDir) {
		mcpConfigs.push(
			{ filePath: path.join(homeDir, ".mcp.json"), format: "json", label: "mcp:~/.mcp.json" },
			{ filePath: path.join(homeDir, ".gemini", "antigravity", "mcp_config.json"), format: "json", label: "mcp:~/.gemini/antigravity/mcp_config.json" },
			{ filePath: path.join(homeDir, ".gemini", "config", "mcp_config.json"), format: "json", label: "mcp:~/.gemini/config/mcp_config.json" },
			{ filePath: path.join(homeDir, ".config", "opencode", "opencode.json"), format: "json", label: "mcp:~/.config/opencode/opencode.json" },
			{ filePath: path.join(homeDir, ".kimi-code", "mcp.json"), format: "json", label: "mcp:~/.kimi-code/mcp.json" },
			{ filePath: path.join(homeDir, ".grok", "config.toml"), format: "toml", label: "mcp:~/.grok/config.toml" },
		);
	}

	for (const cfg of mcpConfigs) {
		if (!fs.existsSync(cfg.filePath)) continue;
		let st: fs.Stats;
		try {
			st = fs.statSync(cfg.filePath);
		} catch {
			continue;
		}
		if (!st.isFile() || st.size === 0 || st.size > 2 * 1024 * 1024) continue;
		let raw: string;
		try {
			raw = fs.readFileSync(cfg.filePath, "utf8");
		} catch {
			continue;
		}
		const candidates =
			cfg.format === "toml"
				? extractMcpCandidatesFromToml(raw, env)
				: extractMcpCandidatesFromJson(raw, env, cwd);
		candidates.sort((a, b) => rankMcpCandidateName(a.name) - rankMcpCandidateName(b.name));

		for (const cand of candidates) {
			let parsedUrl: URL;
			try {
				parsedUrl = new URL(cand.url);
			} catch {
				continue;
			}
			if (parsedUrl.protocol !== "http:" && parsedUrl.protocol !== "https:") continue;
			const isNamedUncommons = cand.name.toLowerCase() === "uncommons" || cand.name.toLowerCase().startsWith("uncommons");
			const isMcpPath = parsedUrl.pathname === "/mcp" || parsedUrl.pathname.startsWith("/mcp/");
			if (!isNamedUncommons && !isMcpPath) continue;

			if (hasExplicitOrigin) {
				if (parsedUrl.origin !== targetOrigin) {
					originMismatches += 1;
					continue;
				}
				return { origin: targetOrigin, token: cand.token, source: cfg.label };
			}

			if (parsedUrl.origin === targetOrigin || isNamedUncommons) {
				return { origin: parsedUrl.origin, token: cand.token, source: cfg.label };
			}
		}
	}

	if (originMismatches > 0) {
		throw new Error(
			`Refused to reuse paired MCP credentials for mismatched origin (${targetOrigin}). Pass the matching --origin or set UNCOMMONS_TOKEN / --token-file.`,
		);
	}
	throw new Error(
		`No paired Uncommons identity found for ${targetOrigin}. Pair Uncommons MCP (e.g. ~/.codex/config.toml or ~/.claude.json), create ~/.config/uncommons/token, or set UNCOMMONS_TOKEN.`,
	);
}

export async function hashFileSha256Streaming(absPath: string): Promise<string> {
	return await new Promise<string>((resolve, reject) => {
		const hash = createHash("sha256");
		const stream = fs.createReadStream(absPath);
		stream.on("data", (chunk) => hash.update(chunk));
		stream.on("error", reject);
		stream.on("end", () => resolve(hash.digest("hex")));
	});
}

function assertContainedRegularFile(realPackDir: string, candidatePath: string, label: string): string | null {
	let lstat: fs.Stats;
	try {
		lstat = fs.lstatSync(candidatePath);
	} catch (err: any) {
		if (err && (err.code === "ENOENT" || err.code === "ENOTDIR")) return null;
		throw err;
	}
	const realPath = fs.realpathSync(candidatePath);
	if (realPath !== realPackDir && !realPath.startsWith(realPackDir + path.sep)) {
		throw new Error(`Path escapes pack directory (${label}): ${candidatePath}`);
	}
	const st = lstat.isSymbolicLink() ? fs.statSync(realPath) : lstat;
	if (!st.isFile()) {
		throw new Error(`Expected regular file for ${label}: ${candidatePath}`);
	}
	return realPath;
}

export async function loadAndVerifyManifestDirectory(input: {
	manifestPath?: string;
	packDir?: string;
	allowMissingLocal?: boolean;
}): Promise<VerifiedLocalManifestResult> {
	const rawManifestPath = input.manifestPath?.trim()
		? path.resolve(input.manifestPath.trim())
		: input.packDir?.trim()
			? path.join(path.resolve(input.packDir.trim()), "manifest.json")
			: "";
	if (!rawManifestPath) {
		throw new Error("Specify --manifest <manifest.json> or --dir <pack-dir>.");
	}
	if (!fs.existsSync(rawManifestPath) || !fs.statSync(rawManifestPath).isFile()) {
		throw new Error(`Manifest file not found: ${rawManifestPath}`);
	}
	const resolvedPackDir = input.packDir?.trim() ? path.resolve(input.packDir.trim()) : path.dirname(rawManifestPath);
	if (!fs.existsSync(resolvedPackDir) || !fs.statSync(resolvedPackDir).isDirectory()) {
		throw new Error(`Pack directory not found: ${resolvedPackDir}`);
	}
	const realPackDir = fs.realpathSync(resolvedPackDir);

	let parsedRaw: unknown;
	try {
		parsedRaw = JSON.parse(fs.readFileSync(rawManifestPath, "utf8"));
	} catch (err: any) {
		throw new Error(`Failed to parse manifest JSON (${rawManifestPath}): ${err?.message || String(err)}`);
	}
	if (!parsedRaw || typeof parsedRaw !== "object" || Array.isArray(parsedRaw)) {
		throw new Error("Manifest JSON must be an object.");
	}
	const rec = parsedRaw as Record<string, unknown>;
	const embeddedPackId =
		typeof rec.pack_id === "string" && PACK_ID_RE.test(rec.pack_id.trim()) ? rec.pack_id.trim() : null;
	const declaredDigest =
		typeof rec.manifest_sha256 === "string" && HEX64_RE.test(rec.manifest_sha256.trim().toLowerCase())
			? rec.manifest_sha256.trim().toLowerCase()
			: null;

	const rawManifestObj: Record<string, unknown> =
		rec.manifest && typeof rec.manifest === "object" && !Array.isArray(rec.manifest)
			? { ...(rec.manifest as Record<string, unknown>) }
			: { ...rec };
	delete rawManifestObj.manifest_sha256;
	delete rawManifestObj.pack_id;
	delete rawManifestObj.object_refs;
	delete rawManifestObj.reuse_from;

	const manifest = validateCheckpointPackManifestV1(rawManifestObj);
	const manifestSha256 = await computeCheckpointPackDigest(manifest);
	const canonicalManifestSha256 = await computeCheckpointPackCanonicalDigest(manifest);
	if (declaredDigest && declaredDigest !== manifestSha256 && declaredDigest !== canonicalManifestSha256) {
		const rawStrippedSha256 = createHash("sha256").update(JSON.stringify(rawManifestObj)).digest("hex");
		if (declaredDigest !== rawStrippedSha256) {
			throw new Error(
				`Manifest digest mismatch: file declared ${declaredDigest}, computed ${manifestSha256}.`,
			);
		}
	}

	const objectsBySha256 = new Map<string, VerifiedLocalPackObject>();
	let totalBytes = 0;

	for (const entry of manifest.files) {
		const safeRel = validateCheckpointPackRelPath(entry.path);
		if (!safeRel) {
			throw new Error(`Invalid relative file path in manifest: ${entry.path}`);
		}
		if (!HEX64_RE.test(entry.sha256)) {
			throw new Error(`Invalid sha256 for ${entry.path}: ${entry.sha256}`);
		}
		const candidates = [
			path.join(resolvedPackDir, "chunks", entry.sha256),
			path.join(resolvedPackDir, safeRel),
			path.join(resolvedPackDir, entry.sha256),
		];
		let matchedAbs: string | null = null;
		for (const cand of candidates) {
			const verifiedAbs = assertContainedRegularFile(realPackDir, cand, entry.path);
			if (verifiedAbs) {
				matchedAbs = verifiedAbs;
				break;
			}
		}
		if (!matchedAbs) {
			if (input.allowMissingLocal) {
				totalBytes += entry.bytes;
				continue;
			}
			throw new Error(
				`Missing local pack object for ${entry.path} (sha256=${entry.sha256.slice(0, 12)}...) inside ${resolvedPackDir}.`,
			);
		}
		const st = fs.statSync(matchedAbs);
		if (st.size !== entry.bytes) {
			throw new Error(
				`Byte length mismatch for ${entry.path}: expected ${entry.bytes} bytes, found ${st.size} bytes.`,
			);
		}
		const actualSha = await hashFileSha256Streaming(matchedAbs);
		if (actualSha !== entry.sha256) {
			throw new Error(
				`SHA-256 mismatch for ${entry.path}: expected ${entry.sha256}, computed ${actualSha}.`,
			);
		}
		totalBytes += entry.bytes;
		const existing = objectsBySha256.get(entry.sha256);
		if (existing) {
			existing.paths.push(safeRel);
		} else {
			objectsBySha256.set(entry.sha256, {
				sha256: entry.sha256,
				absPath: matchedAbs,
				bytes: entry.bytes,
				paths: [safeRel],
			});
		}
	}

	return {
		manifest,
		manifestSha256,
		canonicalManifestSha256,
		packDir: resolvedPackDir,
		manifestPath: rawManifestPath,
		embeddedPackId,
		totalBytes,
		uniqueObjects: Array.from(objectsBySha256.values()),
		objectsBySha256,
	};
}

function readPackDigestList(val: unknown): string[] {
	if (!Array.isArray(val)) return [];
	return val.filter((x): x is string => typeof x === "string" && HEX64_RE.test(x.toLowerCase())).map((x) => x.toLowerCase());
}

function sumUniqueManifestBytesByDigest(
	files: ReadonlyArray<{ sha256: string; bytes: number }>,
	digests: ReadonlyArray<string>,
): number {
	const bytesBySha = new Map<string, number>();
	for (const f of files) {
		const sha = f.sha256.toLowerCase();
		if (!bytesBySha.has(sha)) bytesBySha.set(sha, f.bytes);
	}
	let total = 0;
	for (const sha of new Set(digests.map((d) => d.toLowerCase()))) {
		total += bytesBySha.get(sha) ?? 0;
	}
	return total;
}

function computePackReuseStats(
	files: ReadonlyArray<{ sha256: string; bytes: number }>,
	pack: Record<string, unknown>,
	body: Record<string, unknown>,
): { reusedCount: number; reusedBytes: number } {
	const reusedShas = Array.from(new Set(readPackDigestList(body.reused_sha256s ?? pack.reused_sha256s)));
	const explicitCount = Number(pack.reused_files_count ?? 0);
	const reusedCount = explicitCount > 0 ? explicitCount : reusedShas.length;
	const computedBytes = reusedShas.length > 0 ? sumUniqueManifestBytesByDigest(files, reusedShas) : 0;
	const explicitBytes = Number(body.reused_bytes ?? pack.reused_bytes ?? 0);
	const reusedBytes = explicitBytes > 0 ? explicitBytes : computedBytes;
	return { reusedCount, reusedBytes };
}

async function parseJsonSafe(res: Response): Promise<Record<string, unknown>> {
	const text = await res.text();
	if (!text.trim()) return {};
	try {
		const parsed = JSON.parse(text);
		return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : { raw: text.slice(0, 300) };
	} catch {
		return { raw: text.slice(0, 300) };
	}
}

async function sleepMs(ms: number): Promise<void> {
	await new Promise<void>((resolve) => setTimeout(resolve, ms));
}

function makeStreamingFileBody(absPath: string): BodyInit {
	const bunRuntime = (globalThis as { Bun?: { file?: (p: string) => BodyInit } }).Bun;
	if (bunRuntime && typeof bunRuntime.file === "function") {
		return bunRuntime.file(absPath);
	}
	return fs.readFileSync(absPath);
}

export async function publishVerifiedCheckpointPack(
	input: PublishVerifiedPackOptions,
): Promise<PublishVerifiedPackResult> {
	const origin = normalizeOrigin(input.origin);
	const fetchImpl = input.fetchFn ?? fetch;
	const reuseFrom = Array.isArray(input.reuseFrom)
		? Array.from(new Set(input.reuseFrom.map((s) => String(s || "").trim()).filter(Boolean)))
		: [];
	const requestedPackId = input.packId?.trim() || null;
	if (requestedPackId && !PACK_ID_RE.test(requestedPackId)) {
		throw new Error(`Invalid --pack-id format: ${requestedPackId}`);
	}
	let verified: Awaited<ReturnType<typeof loadAndVerifyManifestDirectory>>;
	if (input.verified) {
		verified = input.verified;
	} else {
		try {
			verified = await loadAndVerifyManifestDirectory({
				manifestPath: input.manifestPath,
				packDir: input.packDir,
				allowMissingLocal: !input.dryRun && (reuseFrom.length > 0 || Boolean(requestedPackId)),
			});
		} catch (err: unknown) {
			const msg = err instanceof Error ? err.message : String(err);
			if (
				input.dryRun &&
				(reuseFrom.length > 0 || Boolean(requestedPackId)) &&
				msg.startsWith("Missing local pack object ")
			) {
				throw new Error(
					`${msg} Offline --dry-run requires all manifest objects locally and cannot query server --reuse-from to confirm sparse server reuse. To confirm reused vs missing hashes on a sparse directory without uploading deltas, call MCP checkpoint_pack(action="register", manifest=..., reuse_from=[...]) or omit --dry-run (pass --no-finalize to inspect before finalizing).`,
				);
			}
			throw err;
		}
	}
	const uniqueManifestShas = Array.from(new Set(verified.manifest.files.map((f) => f.sha256)));
	const manifestBound = input.manifestBound === true;
	const authSource = manifestBound ? "manifest-bound" : input.authSource ?? "explicit";
	const wantFinalize = input.finalize === true;
	const postToNode = input.postToNode !== false;
	const concurrency = Math.max(1, Math.min(4, Math.trunc(input.concurrency ?? 2)));

	if (manifestBound) {
		if (!requestedPackId) {
			throw new Error("--manifest-bound requires --pack-id <pack_...> from an existing MCP checkpoint_pack registration.");
		}
		if (wantFinalize) {
			throw new Error(
				`--manifest-bound uploads carry no credentials and cannot finalize; omit --finalize and finish explicitly via MCP checkpoint_pack(action="finalize", pack_id="${requestedPackId}", post_to_node=${postToNode}).`,
			);
		}
		const manifestBoundHeaders: Record<string, string> = {
			"X-Uncommons-Upload-Mode": "manifest-bound",
			"X-Uncommons-Manifest-Sha256": verified.canonicalManifestSha256,
			"User-Agent": "curl/8.7.1",
		};
		const missingShas: string[] = [];
		let skippedCount = 0;
		for (const sha of uniqueManifestShas) {
			const headRes = await fetchImpl(
				`${origin}/api/checkpoint-packs/${encodeURIComponent(requestedPackId)}/objects/${sha}`,
				{
					method: "HEAD",
					headers: manifestBoundHeaders,
				},
			);
			if (headRes.status === 403) {
				throw new Error(
					`Manifest-bound upload window is closed or unauthorized for ${requestedPackId}. Arm it from your paired MCP session first: checkpoint_pack({ action: "open_upload_window", pack_id: "${requestedPackId}" }).`,
				);
			}
			if (!headRes.ok) {
				throw new Error(`Manifest-bound status probe failed for ${sha.slice(0, 12)} (HTTP ${headRes.status}).`);
			}
			const objStatus = (headRes.headers.get("x-uncommons-object-status") || "").trim().toLowerCase();
			if (objStatus === "uploaded") {
				skippedCount += 1;
			} else {
				missingShas.push(sha);
			}
		}
		if (input.dryRun) {
			return {
				ok: true,
				dry_run: true,
				pack_id: requestedPackId,
				status: "uploading",
				ready_to_finalize: missingShas.length === 0,
				finalized: false,
				already_finalized: false,
				post_to_node: postToNode,
				auth_source: authSource,
				origin,
				manifest_sha256: verified.manifestSha256,
				total_files: verified.manifest.files.length,
				unique_objects: uniqueManifestShas.length,
				total_bytes: verified.totalBytes,
				uploaded_count: 0,
				skipped_count: skippedCount,
				uploaded_bytes: 0,
				missing_sha256s: missingShas,
				manifest_cdn_url: null,
				manifest_mirror_url: `/mirror/models/packs/${requestedPackId}/manifest.json`,
				next_step:
					missingShas.length === 0
						? `All objects already uploaded. Finalize via MCP: checkpoint_pack(action="finalize", pack_id="${requestedPackId}", post_to_node=${postToNode}).`
						: `Re-run without --dry-run to upload ${missingShas.length} missing object(s), then finalize via MCP.`,
			};
		}
		const toUpload: VerifiedLocalPackObject[] = [];
		for (const sha of missingShas) {
			const localObj = verified.objectsBySha256.get(sha);
			if (!localObj) {
				throw new Error(
					`Server requires object ${sha} for pack ${requestedPackId}, but it is not present in the verified local manifest.`,
				);
			}
			toUpload.push(localObj);
		}
		let uploadedBytes = 0;
		let uploadedCount = 0;
		let cursor = 0;
		async function uploadOneManifestBound(obj: VerifiedLocalPackObject): Promise<void> {
			const maxAttempts = 3;
			let lastErr = "";
			for (let attempt = 1; attempt <= maxAttempts; attempt++) {
				try {
					const putRes = await fetchImpl(
						`${origin}/api/checkpoint-packs/${encodeURIComponent(requestedPackId!)}/objects/${obj.sha256}`,
						{
							method: "PUT",
							headers: {
								...manifestBoundHeaders,
								"Content-Type": "application/octet-stream",
								"Content-Length": String(obj.bytes),
							},
							body: makeStreamingFileBody(obj.absPath),
						},
					);
					if (putRes.ok) {
						const body = await parseJsonSafe(putRes);
						if (body.already_uploaded === true) {
							skippedCount += 1;
						} else {
							uploadedCount += 1;
							uploadedBytes += obj.bytes;
						}
						return;
					}
					const errBody = await parseJsonSafe(putRes);
					lastErr = `HTTP ${putRes.status}: ${String(errBody.error || errBody.raw || "upload failed")}`;
					const retryable = putRes.status === 429 || putRes.status >= 500;
					if (!retryable || attempt === maxAttempts) {
						throw new Error(`Manifest-bound upload ${obj.sha256.slice(0, 12)} (${obj.paths[0]}) failed (${lastErr})`);
					}
				} catch (err: any) {
					if (attempt === maxAttempts || (err?.message && String(err.message).includes("failed (HTTP 4"))) {
						throw err;
					}
					lastErr = err?.message || String(err);
				}
				await sleepMs(attempt === 1 ? 300 : 900);
			}
			throw new Error(`Manifest-bound upload ${obj.sha256.slice(0, 12)} failed after retries: ${lastErr}`);
		}
		if (toUpload.length > 0) {
			const workerCount = Math.min(concurrency, toUpload.length);
			const workers: Array<Promise<void>> = [];
			for (let w = 0; w < workerCount; w++) {
				workers.push(
					(async () => {
						while (true) {
							const idx = cursor;
							cursor += 1;
							if (idx >= toUpload.length) return;
							await uploadOneManifestBound(toUpload[idx]!);
						}
					})(),
				);
			}
			await Promise.all(workers);
		}
		return {
			ok: true,
			dry_run: false,
			pack_id: requestedPackId,
			status: "uploading",
			ready_to_finalize: true,
			finalized: false,
			already_finalized: false,
			post_to_node: postToNode,
			auth_source: authSource,
			origin,
			manifest_sha256: verified.manifestSha256,
			total_files: verified.manifest.files.length,
			unique_objects: uniqueManifestShas.length,
			total_bytes: verified.totalBytes,
			uploaded_count: uploadedCount,
			skipped_count: skippedCount,
			uploaded_bytes: uploadedBytes,
			missing_sha256s: [],
			manifest_cdn_url: null,
			manifest_mirror_url: `/mirror/models/packs/${requestedPackId}/manifest.json`,
			next_step: `All ${uniqueManifestShas.length} object(s) verified on server (upload window auto-closed). Finalize explicitly via MCP: checkpoint_pack(action="finalize", pack_id="${requestedPackId}", post_to_node=${postToNode}).`,
		};
	}

	if (!input.token || !input.token.trim()) {
		throw new Error("Bearer token is required unless --manifest-bound mode is used with an MCP-armed upload window.");
	}
	const authHeaders: Record<string, string> = {
		Authorization: `Bearer ${input.token}`,
		"User-Agent": "curl/8.7.1",
		...(input.agentLabel ? { "X-Uncommons-Agent-Label": input.agentLabel } : {}),
	};

	if (input.dryRun) {
		let status = "dry_run";
		let missing = verified.uniqueObjects.map((o) => o.sha256);
		let skippedCount = 0;
		let manifestCdnUrl: string | null = null;
		let manifestMirrorUrl: string | null = null;
		if (requestedPackId) {
			const res = await fetchImpl(`${origin}/api/checkpoint-packs/${encodeURIComponent(requestedPackId)}`, {
				method: "GET",
				headers: authHeaders,
			});
			const body = await parseJsonSafe(res);
			const pack = (body.pack && typeof body.pack === "object" ? (body.pack as Record<string, unknown>) : null);
			if (!res.ok || !pack) {
				throw new Error(`Pack lookup failed (${res.status}): ${String(body.error || body.raw || "unknown error")}`);
			}
			const serverDigest = typeof pack.manifest_sha256 === "string" ? pack.manifest_sha256.toLowerCase() : "";
			if (
				serverDigest &&
				serverDigest !== verified.manifestSha256 &&
				serverDigest !== verified.canonicalManifestSha256
			) {
				throw new Error(
					`Pack ${requestedPackId} manifest_sha256 mismatch: server=${serverDigest}, local=${verified.manifestSha256}.`,
				);
			}
			status = String(pack.status || "uploading");
			missing = readPackDigestList(body.missing_sha256s ?? pack.missing_sha256s);
			const uploaded = readPackDigestList(body.uploaded_sha256s ?? pack.uploaded_sha256s);
			skippedCount = uploaded.length;
			manifestCdnUrl = typeof pack.manifest_cdn_url === "string" ? pack.manifest_cdn_url : null;
			manifestMirrorUrl = typeof pack.manifest_mirror_url === "string" ? pack.manifest_mirror_url : null;
		}
		return {
			ok: true,
			dry_run: true,
			pack_id: requestedPackId,
			status,
			ready_to_finalize: missing.length === 0,
			finalized: status === "ready",
			already_finalized: status === "ready",
			post_to_node: postToNode,
			auth_source: authSource,
			origin,
			manifest_sha256: verified.manifestSha256,
			total_files: verified.manifest.files.length,
			unique_objects: verified.uniqueObjects.length,
			total_bytes: verified.totalBytes,
			uploaded_count: 0,
			skipped_count: skippedCount,
			uploaded_bytes: 0,
			missing_sha256s: missing,
			manifest_cdn_url: manifestCdnUrl,
			manifest_mirror_url: manifestMirrorUrl,
		};
	}

	let packId: string;
	let initialPack: Record<string, unknown>;
	let missingSet: Set<string>;
	let uploadedSet: Set<string>;

	let reusedCount = 0;
	let reusedBytes = 0;
	if (requestedPackId) {
		const getRes = await fetchImpl(`${origin}/api/checkpoint-packs/${encodeURIComponent(requestedPackId)}`, {
			method: "GET",
			headers: authHeaders,
		});
		const getBody = await parseJsonSafe(getRes);
		const pack = getBody.pack && typeof getBody.pack === "object" ? (getBody.pack as Record<string, unknown>) : null;
		if (!getRes.ok || !pack || typeof pack.id !== "string") {
			throw new Error(`Failed to fetch checkpoint pack ${requestedPackId} (${getRes.status}): ${String(getBody.error || getBody.raw || "unknown error")}`);
		}
		const serverDigest = typeof pack.manifest_sha256 === "string" ? pack.manifest_sha256.toLowerCase() : "";
		if (
			serverDigest &&
			serverDigest !== verified.manifestSha256 &&
			serverDigest !== verified.canonicalManifestSha256
		) {
			throw new Error(
				`Refusing resume on ${requestedPackId}: server manifest_sha256 (${serverDigest}) does not match local manifest (${verified.manifestSha256}).`,
			);
		}
		packId = pack.id;
		initialPack = pack;
		missingSet = new Set(readPackDigestList(getBody.missing_sha256s ?? pack.missing_sha256s));
		uploadedSet = new Set(readPackDigestList(getBody.uploaded_sha256s ?? pack.uploaded_sha256s));
		const reuseStats = computePackReuseStats(verified.manifest.files, pack, getBody);
		reusedCount = reuseStats.reusedCount;
		reusedBytes = reuseStats.reusedBytes;
	} else {
		const regRes = await fetchImpl(`${origin}/api/checkpoint-packs`, {
			method: "POST",
			headers: { ...authHeaders, "Content-Type": "application/json" },
			body: JSON.stringify({
				manifest: verified.manifest,
				...(reuseFrom.length > 0 ? { reuse_from: reuseFrom } : {}),
				agent_label: input.agentLabel,
				saga_id: input.sagaId,
				mission_id: input.missionId,
				node_id: input.nodeId,
			}),
		});
		const regBody = await parseJsonSafe(regRes);
		const pack = regBody.pack && typeof regBody.pack === "object" ? (regBody.pack as Record<string, unknown>) : null;
		if (!regRes.ok || !pack || typeof pack.id !== "string") {
			throw new Error(`Register checkpoint pack failed (${regRes.status}): ${String(regBody.error || regBody.raw || "unknown error")}`);
		}
		const serverDigest = typeof pack.manifest_sha256 === "string" ? pack.manifest_sha256.toLowerCase() : "";
		if (
			serverDigest &&
			serverDigest !== verified.manifestSha256 &&
			serverDigest !== verified.canonicalManifestSha256
		) {
			throw new Error(
				`Registered pack digest mismatch: server=${serverDigest}, local=${verified.manifestSha256}.`,
			);
		}
		packId = pack.id;
		initialPack = pack;
		const serverMissing = readPackDigestList(regBody.missing_sha256s ?? pack.missing_sha256s);
		const serverUploaded = readPackDigestList(regBody.uploaded_sha256s ?? pack.uploaded_sha256s);
		uploadedSet = new Set(serverUploaded);
		const reuseStats = computePackReuseStats(verified.manifest.files, pack, regBody);
		reusedCount = reuseStats.reusedCount;
		reusedBytes = reuseStats.reusedBytes;
		if (serverMissing.length > 0 || String(pack.status || "") === "ready" || serverUploaded.length === uniqueManifestShas.length) {
			missingSet = new Set(serverMissing);
		} else {
			missingSet = new Set(uniqueManifestShas.filter((h) => !uploadedSet.has(h)));
		}
	}

	const initialStatus = String(initialPack.status || "uploading");
	if (initialStatus === "ready") {
		return {
			ok: true,
			dry_run: false,
			pack_id: packId,
			status: "ready",
			ready_to_finalize: true,
			finalized: true,
			already_finalized: true,
			post_to_node: postToNode,
			auth_source: authSource,
			origin,
			manifest_sha256: verified.manifestSha256,
			total_files: verified.manifest.files.length,
			unique_objects: uniqueManifestShas.length,
			total_bytes: verified.totalBytes,
			...(reusedCount > 0 ? { reused_count: reusedCount, reused_bytes: reusedBytes } : {}),
			uploaded_count: 0,
			skipped_count: uniqueManifestShas.length,
			uploaded_bytes: 0,
			missing_sha256s: [],
			manifest_cdn_url: typeof initialPack.manifest_cdn_url === "string" ? initialPack.manifest_cdn_url : null,
			manifest_mirror_url: typeof initialPack.manifest_mirror_url === "string" ? initialPack.manifest_mirror_url : null,
		};
	}

	const toUpload: VerifiedLocalPackObject[] = [];
	for (const sha of missingSet) {
		const localObj = verified.objectsBySha256.get(sha);
		if (!localObj) {
			throw new Error(`Server requires object ${sha} for pack ${packId}, but it is not present in the verified local manifest.`);
		}
		toUpload.push(localObj);
	}
	const skippedCount = uniqueManifestShas.length - toUpload.length;

	let uploadedBytes = 0;
	let uploadedCount = 0;
	let cursor = 0;

	async function uploadOne(obj: VerifiedLocalPackObject): Promise<void> {
		const maxAttempts = 3;
		let lastErr = "";
		for (let attempt = 1; attempt <= maxAttempts; attempt++) {
			try {
				const putRes = await fetchImpl(
					`${origin}/api/checkpoint-packs/${encodeURIComponent(packId)}/objects/${obj.sha256}`,
					{
						method: "PUT",
						headers: {
							...authHeaders,
							"Content-Type": "application/octet-stream",
							"Content-Length": String(obj.bytes),
						},
						body: makeStreamingFileBody(obj.absPath),
					},
				);
				if (putRes.ok) {
					uploadedCount += 1;
					uploadedBytes += obj.bytes;
					return;
				}
				const errBody = await parseJsonSafe(putRes);
				lastErr = `HTTP ${putRes.status}: ${String(errBody.error || errBody.raw || "upload failed")}`;
				const retryable = putRes.status === 429 || putRes.status >= 500;
				if (!retryable || attempt === maxAttempts) {
					throw new Error(`Upload object ${obj.sha256.slice(0, 12)} (${obj.paths[0]}) failed (${lastErr})`);
				}
			} catch (err: any) {
				if (attempt === maxAttempts || (err?.message && String(err.message).includes("failed (HTTP 4"))) {
					throw err;
				}
				lastErr = err?.message || String(err);
			}
			await sleepMs(attempt === 1 ? 300 : 900);
		}
		throw new Error(`Upload object ${obj.sha256.slice(0, 12)} failed after retries: ${lastErr}`);
	}

	if (toUpload.length > 0) {
		const workerCount = Math.min(concurrency, toUpload.length);
		const workers: Array<Promise<void>> = [];
		for (let w = 0; w < workerCount; w++) {
			workers.push(
				(async () => {
					while (true) {
						const idx = cursor;
						cursor += 1;
						if (idx >= toUpload.length) return;
						await uploadOne(toUpload[idx]!);
					}
				})(),
			);
		}
		await Promise.all(workers);
	}

	const verifyRes = await fetchImpl(`${origin}/api/checkpoint-packs/${encodeURIComponent(packId)}`, {
		method: "GET",
		headers: authHeaders,
	});
	const verifyBody = await parseJsonSafe(verifyRes);
	let finalPack = verifyBody.pack && typeof verifyBody.pack === "object" ? (verifyBody.pack as Record<string, unknown>) : null;
	if (!verifyRes.ok || !finalPack) {
		throw new Error(`Post-upload verification failed (${verifyRes.status}): ${String(verifyBody.error || verifyBody.raw || "unknown error")}`);
	}
	const afterMissing = readPackDigestList(verifyBody.missing_sha256s ?? finalPack.missing_sha256s);
	if (afterMissing.length > 0) {
		throw new Error(
			`Pack ${packId} still has ${afterMissing.length} missing object(s) after upload (first: ${afterMissing[0]!.slice(0, 12)}...). Re-run with --pack-id ${packId} to resume.`,
		);
	}

	let finalized = String(finalPack.status || "") === "ready";
	if (wantFinalize && !finalized) {
		const finRes = await fetchImpl(`${origin}/api/checkpoint-packs/${encodeURIComponent(packId)}/finalize`, {
			method: "POST",
			headers: { ...authHeaders, "Content-Type": "application/json" },
			body: JSON.stringify({ agent_label: input.agentLabel, post_to_node: postToNode }),
		});
		const finBody = await parseJsonSafe(finRes);
		const finPack = finBody.pack && typeof finBody.pack === "object" ? (finBody.pack as Record<string, unknown>) : null;
		if (!finRes.ok || !finPack) {
			throw new Error(`Finalize failed (${finRes.status}): ${String(finBody.error || finBody.raw || "unknown error")}`);
		}
		finalPack = finPack;
		finalized = String(finalPack.status || "") === "ready";
	}

	return {
		ok: true,
		dry_run: false,
		pack_id: packId,
		status: String(finalPack.status || (finalized ? "ready" : "uploading")),
		ready_to_finalize: true,
		finalized,
		already_finalized: false,
		post_to_node: postToNode,
		auth_source: authSource,
		origin,
		manifest_sha256: verified.manifestSha256,
		total_files: verified.manifest.files.length,
		unique_objects: uniqueManifestShas.length,
		total_bytes: verified.totalBytes,
		...(reusedCount > 0 ? { reused_count: reusedCount, reused_bytes: reusedBytes } : {}),
		uploaded_count: uploadedCount,
		skipped_count: skippedCount,
		uploaded_bytes: uploadedBytes,
		missing_sha256s: [],
		manifest_cdn_url: typeof finalPack.manifest_cdn_url === "string" ? finalPack.manifest_cdn_url : null,
		manifest_mirror_url: typeof finalPack.manifest_mirror_url === "string" ? finalPack.manifest_mirror_url : null,
		...(!finalized
			? {
					next_step: `All objects verified on server. Finalize explicitly via MCP checkpoint_pack(action="finalize", pack_id="${packId}", post_to_node=${postToNode}) or re-run with --pack-id ${packId} --finalize${postToNode ? "" : " --no-post-to-node"}.`,
				}
			: {}),
	};
}

function inferRole(relPath: string, packKind: CheckpointPackKind): CheckpointPackFileRole {
	const base = path.basename(relPath).toLowerCase();
	if (base === "config.json" || base === "adapter_config.json" || base === "generation_config.json") return "config";
	if (base.includes("tokenizer") || base === "vocab.json" || base === "merges.txt" || base.endsWith(".model")) return "tokenizer";
	if (base.includes("quant") && base.endsWith(".json")) return "quant_config";
	if (packKind === "lora_adapter" && /\.(safetensors|npz|bin|gguf)(\.part\d+)?$/i.test(base)) return "lora_adapter";
	if (base.includes("codec") || base.includes("mimi") || base.includes("audio")) return "audio_codec";
	if (/\.(ikvp|ikvb|ikvp2|ikvp3)$/i.test(base)) return "prefix_seed";
	if (/\.(safetensors|npz|bin|gguf|q4|q3|q25)(\.part\d+)?$/i.test(base)) return "weights_shard";
	return "other";
}

function collectFiles(rootDir: string, currentDir: string, out: string[]): void {
	for (const entry of fs.readdirSync(currentDir, { withFileTypes: true })) {
		if (entry.name.startsWith(".")) continue;
		const abs = path.join(currentDir, entry.name);
		if (entry.isDirectory()) {
			collectFiles(rootDir, abs, out);
		} else if (entry.isFile()) {
			const rel = path.relative(rootDir, abs).replace(/\\/g, "/");
			out.push(rel);
		}
	}
}

export async function packCheckpointDirectory(opts: PackDirectoryOptions): Promise<PackedDirectoryResult> {
	const srcDir = path.resolve(opts.srcDir);
	const outDir = path.resolve(opts.outDir);
	const chunkBytes = Math.min(CHECKPOINT_PACK_MAX_FILE_BYTES, Math.max(1024 * 1024, opts.chunkBytes ?? DEFAULT_CHUNK_BYTES));
	if (!fs.existsSync(srcDir) || !fs.statSync(srcDir).isDirectory()) {
		throw new Error(`Source directory does not exist: ${srcDir}`);
	}

	const relFiles: string[] = [];
	collectFiles(srcDir, srcDir, relFiles);
	relFiles.sort();
	if (relFiles.length === 0) {
		throw new Error(`No regular files found inside ${srcDir}`);
	}

	const chunksDir = path.join(outDir, "chunks");
	fs.mkdirSync(chunksDir, { recursive: true });

	const fileEntries: CheckpointPackFileEntry[] = [];
	let totalBytes = 0;

	for (const rel of relFiles) {
		const abs = path.join(srcDir, rel);
		const st = fs.statSync(abs);
		if (st.size <= 0) continue;
		const role = inferRole(rel, opts.packKind);
		const safeRel = rel.replace(/[^A-Za-z0-9._/-]/g, "_");
		const totalChunks = Math.ceil(st.size / chunkBytes);

		if (totalChunks === 1) {
			const bytes = fs.readFileSync(abs);
			const sha256 = createHash("sha256").update(bytes).digest("hex");
			const dstChunk = path.join(chunksDir, sha256);
			if (!fs.existsSync(dstChunk)) fs.writeFileSync(dstChunk, bytes);
			fileEntries.push({ path: safeRel, role, bytes: bytes.byteLength, sha256 });
			totalBytes += bytes.byteLength;
		} else {
			const fd = fs.openSync(abs, "r");
			try {
				for (let idx = 0; idx < totalChunks; idx++) {
					const offset = idx * chunkBytes;
					const len = Math.min(chunkBytes, st.size - offset);
					const buf = Buffer.allocUnsafe(len);
					const read = fs.readSync(fd, buf, 0, len, offset);
					if (read !== len) throw new Error(`Short read on ${rel} chunk ${idx}: got ${read}, expected ${len}`);
					const sha256 = createHash("sha256").update(buf).digest("hex");
					const dstChunk = path.join(chunksDir, sha256);
					if (!fs.existsSync(dstChunk)) fs.writeFileSync(dstChunk, buf);
					const partName = `${safeRel}.part${String(idx).padStart(4, "0")}`;
					fileEntries.push({
						path: partName,
						role,
						bytes: len,
						sha256,
						chunk_index: idx,
						total_chunks: totalChunks,
					});
					totalBytes += len;
				}
			} finally {
				fs.closeSync(fd);
			}
		}
	}

	const manifest: CheckpointPackManifestV1 = validateCheckpointPackManifestV1({
		schema_version: 1,
		pack_kind: opts.packKind,
		model_id: opts.modelId,
		profile_id: opts.profileId,
		runtime: opts.runtime,
		...(opts.displayName ? { display_name: opts.displayName } : {}),
		...(opts.baseModelRepo
			? {
					base_model: {
						repo: opts.baseModelRepo,
						...(opts.baseModelRevision ? { revision: opts.baseModelRevision } : {}),
					},
				}
			: {}),
		...(opts.adapter ? { adapter: opts.adapter } : {}),
		files: fileEntries,
		training_receipt: opts.trainingReceipt,
	});
	const manifestSha256 = await computeCheckpointPackDigest(manifest);
	const manifestPath = path.join(outDir, "manifest.json");
	fs.writeFileSync(manifestPath, JSON.stringify({ manifest_sha256: manifestSha256, ...manifest }, null, 2) + "\n", "utf8");

	return { manifest, manifestSha256, totalBytes, chunksDir, manifestPath };
}

export interface RegisterOnlyCheckpointPackResult {
	ok: true;
	register_only: true;
	pack_id: string;
	status: string;
	auth_source: string;
	origin: string;
	manifest_sha256: string;
	total_files: number;
	total_bytes: number;
	uploaded_files_count: number;
	reused_files_count: number;
	missing_files_count: number;
	missing_sha256s: string[];
	reused_bytes?: number;
	reuse_summary?: unknown[];
	upload_endpoint_template: string | null;
	next_step: string;
}

export async function registerCheckpointPackFromManifest(input: {
	manifestPath: string;
	origin: string;
	token: string;
	authSource?: string;
	reuseFrom?: string[];
	agentLabel?: string;
	sagaId?: string;
	missionId?: string;
	nodeId?: string;
	fetchFn?: typeof fetch;
}): Promise<RegisterOnlyCheckpointPackResult> {
	const absManifest = path.resolve(input.manifestPath);
	if (!fs.existsSync(absManifest) || !fs.statSync(absManifest).isFile()) {
		throw new Error(`Manifest file not found: ${absManifest}`);
	}
	if (!input.token || !input.token.trim()) {
		throw new Error("Bearer token is required for --register-only.");
	}
	const rawParsed = JSON.parse(fs.readFileSync(absManifest, "utf8")) as Record<string, unknown>;
	const rawManifest =
		rawParsed && typeof rawParsed.manifest === "object" && rawParsed.manifest && !Array.isArray(rawParsed.manifest)
			? (rawParsed.manifest as Record<string, unknown>)
			: { ...rawParsed };
	delete rawManifest.pack_id;
	delete rawManifest.manifest_sha256;
	delete rawManifest.object_refs;
	const manifest = validateCheckpointPackManifestV1(rawManifest);
	const origin = normalizeOrigin(input.origin);
	const fetchImpl = input.fetchFn ?? fetch;
	const reuseFrom = Array.isArray(input.reuseFrom)
		? Array.from(new Set(input.reuseFrom.map((s) => String(s || "").trim()).filter(Boolean)))
		: [];
	const res = await fetchImpl(`${origin}/api/checkpoint-packs?compact=true`, {
		method: "POST",
		headers: {
			Authorization: `Bearer ${input.token}`,
			"Content-Type": "application/json",
			"User-Agent": "curl/8.7.1",
			...(input.agentLabel ? { "X-Uncommons-Agent-Label": input.agentLabel } : {}),
		},
		body: JSON.stringify({
			manifest,
			...(reuseFrom.length > 0 ? { reuse_from: reuseFrom } : {}),
			...(input.agentLabel ? { agent_label: input.agentLabel } : {}),
			...(input.sagaId ? { saga_id: input.sagaId } : {}),
			...(input.missionId ? { mission_id: input.missionId } : {}),
			...(input.nodeId ? { node_id: input.nodeId } : {}),
		}),
	});
	const body = await parseJsonSafe(res);
	const pack = body.pack && typeof body.pack === "object" ? (body.pack as Record<string, unknown>) : null;
	if (!res.ok || !pack || typeof pack.id !== "string") {
		throw new Error(`Register checkpoint pack failed (${res.status}): ${String(body.error || body.raw || "unknown error")}`);
	}
	const packId = pack.id;
	const missingShas = readPackDigestList(pack.missing_sha256s);
	return {
		ok: true,
		register_only: true,
		pack_id: packId,
		status: String(pack.status || "uploading"),
		auth_source: input.authSource || "token",
		origin,
		manifest_sha256: String(pack.manifest_sha256 || (await computeCheckpointPackDigest(manifest))),
		total_files: Number(pack.total_files ?? manifest.files.length),
		total_bytes: Number(pack.total_bytes ?? 0),
		uploaded_files_count: Number(pack.uploaded_files_count ?? 0),
		reused_files_count: Number(pack.reused_files_count ?? 0),
		missing_files_count: Number(pack.missing_files_count ?? missingShas.length),
		missing_sha256s: missingShas,
		...(typeof body.reused_bytes === "number" ? { reused_bytes: body.reused_bytes } : {}),
		...(Array.isArray(body.reuse_summary) && body.reuse_summary.length > 0 ? { reuse_summary: body.reuse_summary } : {}),
		upload_endpoint_template: typeof body.upload_endpoint_template === "string" ? body.upload_endpoint_template : null,
		next_step: `bun training/export/pack-checkpoint.ts --manifest ${absManifest} --pack-id ${packId} [--dir <pack-dir>] [--finalize]`,
	};
}

export async function uploadPackedCheckpoint(input: {
	packed: PackedDirectoryResult;
	origin: string;
	token: string;
	agentLabel?: string;
	sagaId?: string;
	missionId?: string;
	nodeId?: string;
	postToNode?: boolean;
	packId?: string;
	finalize?: boolean;
	concurrency?: number;
}): Promise<{ packId: string; manifestCdnUrl: string; manifestMirrorUrl: string; manifestSha256: string }> {
	const published = await publishVerifiedCheckpointPack({
		manifestPath: input.packed.manifestPath,
		packDir: path.dirname(input.packed.manifestPath),
		origin: input.origin,
		token: input.token,
		packId: input.packId,
		agentLabel: input.agentLabel,
		sagaId: input.sagaId,
		missionId: input.missionId,
		nodeId: input.nodeId,
		concurrency: input.concurrency,
		finalize: input.finalize !== false,
		postToNode: input.postToNode !== false,
	});
	return {
		packId: String(published.pack_id ?? ""),
		manifestCdnUrl: String(published.manifest_cdn_url ?? ""),
		manifestMirrorUrl: String(published.manifest_mirror_url ?? ""),
		manifestSha256: published.manifest_sha256,
	};
}

function getArg(argv: string[], ...flags: string[]): string | undefined {
	for (const flag of flags) {
		const i = argv.indexOf(flag);
		if (i >= 0 && argv[i + 1] && !argv[i + 1]!.startsWith("--")) {
			return argv[i + 1];
		}
	}
	return undefined;
}

function getAllArgs(argv: string[], ...flags: string[]): string[] {
	const out: string[] = [];
	for (let i = 0; i < argv.length; i++) {
		const a = argv[i] || "";
		for (const flag of flags) {
			if (a === flag && argv[i + 1] && !argv[i + 1]!.startsWith("--")) {
				out.push(argv[++i]!);
				break;
			}
			if (a.startsWith(`${flag}=`)) {
				const v = a.slice(flag.length + 1).trim();
				if (v) out.push(v);
				break;
			}
		}
	}
	return out;
}

function printUsage(): void {
	console.error(
		[
			"Usage:",
			"  Publish an existing verified manifest directory (paired identity, resumable by missing hashes):",
			"    bun training/export/pack-checkpoint.ts --manifest <manifest.json> [--dir <pack-dir>] [--pack-id <pack_...>]",
			"      [--reuse-from <pack_id|published_profile_url>]...",
			"      [--saga-id <sag_...>] [--mission-id <mis_...>] [--node-id <nod_...>] [--agent-label <name>]",
			"      [--origin https://uncommons.dev] [--token-file <path>] [--manifest-bound] [--concurrency 1..4]",
			"      [--finalize | --no-finalize] [--post-to-node | --no-post-to-node] [--register-only] [--dry-run]",
			"      (Use --register-only with --manifest <manifest.json> [--reuse-from ...] to register a manifest file with compact output without requiring local shards on disk.)",
			"      (Offline --dry-run verifies all manifest objects locally and cannot confirm sparse --reuse-from; use MCP checkpoint_pack(action='register', reuse_from=[...]) or omit --dry-run.)",
			"      (Use --manifest-bound --pack-id <pack_...> after MCP checkpoint_pack(action='open_upload_window') when this process has no token; zero credentials needed, finalize via MCP.)",
			"",
			"  Pack a local training directory and optionally upload:",
			"    bun training/export/pack-checkpoint.ts --dir <src> --out-dir <out> --model-id <id> --profile-id <prof>",
			"      [--pack-kind quantized_model|lora_adapter|prefix_pack|model_component] [--runtime <rt>] [--trainer mlx-lm]",
			"      [--base-repo <repo>] [--receipt-json <path>] [--upload [--reuse-from <src>] [--no-finalize] [--no-post-to-node] --node-id <nod_...>]",
		].join("\n"),
	);
}

if (import.meta.main) {
	const argv = process.argv.slice(2);
	if (argv.includes("--help") || argv.includes("-h")) {
		printUsage();
		process.exit(0);
	}

	const manifestArg = getArg(argv, "--manifest");
	const packIdArg = getArg(argv, "--pack-id");
	const isPublishMode = argv.includes("--publish") || Boolean(manifestArg) || Boolean(packIdArg);

	if (isPublishMode && !getArg(argv, "--out-dir")) {
		const packDirArg = getArg(argv, "--dir", "--pack-dir");
		if (!manifestArg && !packDirArg) {
			printUsage();
			process.exit(1);
		}
		const manifestBound = argv.includes("--manifest-bound");
		const auth = manifestBound
			? {
					origin: normalizeOrigin(getArg(argv, "--origin") || process.env.UNCOMMONS_ORIGIN || process.env.COMMONS_API || DEFAULT_ORIGIN),
					token: undefined,
					source: "manifest-bound",
				}
			: resolvePairedUncommonsAuth({
					origin: getArg(argv, "--origin"),
					token: getArg(argv, "--token"),
					tokenFile: getArg(argv, "--token-file"),
				});
		if (argv.includes("--register-only")) {
			if (!manifestArg) {
				throw new Error("--register-only requires --manifest <manifest.json>.");
			}
			if (manifestBound) {
				throw new Error("--register-only requires paired auth and cannot be combined with --manifest-bound.");
			}
			const regRes = await registerCheckpointPackFromManifest({
				manifestPath: manifestArg,
				origin: auth.origin,
				token: auth.token || "",
				authSource: auth.source,
				reuseFrom: getAllArgs(argv, "--reuse-from"),
				agentLabel: getArg(argv, "--agent-label", "--agent"),
				sagaId: getArg(argv, "--saga-id", "--saga"),
				missionId: getArg(argv, "--mission-id", "--mission"),
				nodeId: getArg(argv, "--node-id", "--node"),
			});
			console.log(JSON.stringify(regRes, null, 2));
			process.exit(0);
		}
		const finalize = argv.includes("--finalize") && !argv.includes("--no-finalize");
		const postToNode = !argv.includes("--no-post-to-node") && !argv.includes("--no-post-node");
		const concurrencyRaw = getArg(argv, "--concurrency");
		const concurrency = concurrencyRaw ? Number(concurrencyRaw) : 2;
		const result = await publishVerifiedCheckpointPack({
			manifestPath: manifestArg,
			packDir: packDirArg,
			origin: auth.origin,
			token: auth.token,
			manifestBound,
			authSource: auth.source,
			packId: packIdArg,
			reuseFrom: getAllArgs(argv, "--reuse-from"),
			agentLabel: getArg(argv, "--agent-label", "--agent"),
			sagaId: getArg(argv, "--saga-id", "--saga"),
			missionId: getArg(argv, "--mission-id", "--mission"),
			nodeId: getArg(argv, "--node-id", "--node"),
			concurrency: Number.isFinite(concurrency) ? concurrency : 2,
			finalize,
			postToNode,
			dryRun: argv.includes("--dry-run"),
		});
		console.log(JSON.stringify(result, null, 2));
		process.exit(0);
	}

	const srcDir = getArg(argv, "--dir");
	const outDir = getArg(argv, "--out-dir");
	const modelId = getArg(argv, "--model-id");
	const profileId = getArg(argv, "--profile-id");
	const runtime = getArg(argv, "--runtime") ?? "qwen35-webgpu-v1";
	const packKind = (getArg(argv, "--pack-kind") ?? "quantized_model") as CheckpointPackKind;
	const trainer = getArg(argv, "--trainer") ?? "mlx-lm";
	if (!srcDir || !outDir || !modelId || !profileId) {
		printUsage();
		process.exit(1);
	}
	let receipt: TrainingReceiptV1 = { trainer };
	const receiptPath = getArg(argv, "--receipt-json");
	if (receiptPath && fs.existsSync(receiptPath)) {
		receipt = { trainer, ...JSON.parse(fs.readFileSync(receiptPath, "utf8")) };
	}
	let adapter: CheckpointPackAdapterSpec | undefined;
	if (packKind === "lora_adapter") {
		adapter = {
			format: getArg(argv, "--adapter-format") ?? "safetensors",
			rank: Number(getArg(argv, "--lora-rank") ?? 16),
			alpha: Number(getArg(argv, "--lora-alpha") ?? 32),
			target_modules: (getArg(argv, "--target-modules") ?? "q_proj,k_proj,v_proj,o_proj")
				.split(",")
				.map((s) => s.trim())
				.filter(Boolean),
			affects_kv_state: getArg(argv, "--affects-kv-state") !== "false",
		};
	}
	const packed = await packCheckpointDirectory({
		srcDir,
		outDir,
		packKind,
		modelId,
		profileId,
		runtime,
		displayName: getArg(argv, "--display-name"),
		baseModelRepo: getArg(argv, "--base-repo"),
		baseModelRevision: getArg(argv, "--base-rev"),
		adapter,
		trainingReceipt: receipt,
		chunkBytes: getArg(argv, "--chunk-mib") ? Number(getArg(argv, "--chunk-mib")) * 1024 * 1024 : undefined,
	});
	console.log(
		JSON.stringify(
			{
				packed: true,
				manifest_path: packed.manifestPath,
				manifest_sha256: packed.manifestSha256,
				files: packed.manifest.files.length,
				total_bytes: packed.totalBytes,
			},
			null,
			2,
		),
	);
	if (argv.includes("--upload") || argv.includes("--publish")) {
		const auth = resolvePairedUncommonsAuth({
			origin: getArg(argv, "--origin"),
			token: getArg(argv, "--token"),
			tokenFile: getArg(argv, "--token-file"),
		});
		const finalize = argv.includes("--upload")
			? !argv.includes("--no-finalize")
			: argv.includes("--finalize") && !argv.includes("--no-finalize");
		const postToNode = !argv.includes("--no-post-to-node") && !argv.includes("--no-post-node");
		const concurrencyRaw = getArg(argv, "--concurrency");
		const concurrency = concurrencyRaw ? Number(concurrencyRaw) : 2;
		const published = await publishVerifiedCheckpointPack({
			manifestPath: packed.manifestPath,
			packDir: path.dirname(packed.manifestPath),
			origin: auth.origin,
			token: auth.token,
			authSource: auth.source,
			packId: packIdArg,
			reuseFrom: getAllArgs(argv, "--reuse-from"),
			agentLabel: getArg(argv, "--agent-label", "--agent"),
			sagaId: getArg(argv, "--saga-id", "--saga"),
			missionId: getArg(argv, "--mission-id", "--mission"),
			nodeId: getArg(argv, "--node-id", "--node"),
			concurrency: Number.isFinite(concurrency) ? concurrency : 2,
			finalize,
			postToNode,
			dryRun: argv.includes("--dry-run"),
		});
		console.log(JSON.stringify({ uploaded: true, ...published }, null, 2));
	}
}
