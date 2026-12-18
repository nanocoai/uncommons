// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Zero-dependency ByteLevel BPE tokenizer compatible with HuggingFace `tokenizer.json`
// (supports both string "a b" and tuple ["a", "b"] merge entries, added special tokens,
// GPT-2/Tiktoken reversible byte<->unicode mapping, and streaming UTF-8 decoding).

export interface HfAddedToken {
	id: number;
	content: string;
	special?: boolean;
	single_word?: boolean;
	lstrip?: boolean;
	rstrip?: boolean;
}

export interface HfPreTokenizer {
	type?: string;
	add_prefix_space?: boolean;
	use_regex?: boolean;
	pretokenizers?: HfPreTokenizer[];
	pattern?: { Regex?: string };
	behavior?: string;
	invert?: boolean;
}

export interface HfTokenizerJson {
	version?: string;
	added_tokens?: HfAddedToken[];
	model: {
		type?: string;
		vocab: Record<string, number>;
		merges: (string | [string, string])[];
		ignore_merges?: boolean;
		dropout?: number | null;
		continuing_subword_prefix?: string | null;
		end_of_word_suffix?: string | null;
		byte_fallback?: boolean;
	};
	pre_tokenizer?: HfPreTokenizer;
	normalizer?: unknown;
	post_processor?: { type?: string } | null;
	decoder?: { type?: string } | null;
}

/** Standard GPT-2 / HuggingFace ByteLevel reversible mapping of all 256 byte values to printable Unicode. */
function buildByteUnicodeTables(): { byteToChar: string[]; charToByte: Map<string, number> } {
	const bs: number[] = [];
	for (let b = 33; b <= 126; b++) bs.push(b); // '!'..'~'
	for (let b = 161; b <= 172; b++) bs.push(b); // '¡'..'¬'
	for (let b = 174; b <= 255; b++) bs.push(b); // '®'..'ÿ'
	const cs = bs.slice();
	let n = 0;
	for (let b = 0; b < 256; b++) {
		if (!bs.includes(b)) {
			bs.push(b);
			cs.push(256 + n);
			n++;
		}
	}
	const byteToChar = new Array<string>(256);
	const charToByte = new Map<string, number>();
	for (let i = 0; i < bs.length; i++) {
		const ch = String.fromCharCode(cs[i]!);
		byteToChar[bs[i]!] = ch;
		charToByte.set(ch, bs[i]!);
	}
	return { byteToChar, charToByte };
}

const { byteToChar: BYTE_TO_CHAR, charToByte: CHAR_TO_BYTE } = buildByteUnicodeTables();
const BYTE_TO_CHAR_CODE = new Uint16Array(256);
for (let b = 0; b < 256; b++) BYTE_TO_CHAR_CODE[b] = BYTE_TO_CHAR[b]!.charCodeAt(0);
const UTF8_ENC = new TextEncoder();
const UTF8_STRICT_DEC = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

// Standard GPT-2 / ByteLevel pre-tokenization pattern (Unicode-aware, runs natively in V8/JSC).
const PRE_TOK_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

// Only this published split pattern is known to preserve the word boundaries used below.
const CONTRACTION = String.raw`(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?`;
const INKLING_SPLIT = String.raw`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+` + CONTRACTION +
	String.raw`|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*` + CONTRACTION +
	String.raw`|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`;

function preTokenizer(json: HfTokenizerJson): { regex: RegExp | null; prefix: boolean } {
	const pre = json.pre_tokenizer ?? { type: "ByteLevel" };
	if (pre.type === "ByteLevel") return { regex: pre.use_regex === false ? null : PRE_TOK_RE, prefix: !!pre.add_prefix_space };
	if (pre.type === "Sequence" && pre.pretokenizers?.length === 2) {
		const [split, bytes] = pre.pretokenizers;
		if (split?.type === "Split" && split.behavior === "Isolated" && !split.invert && typeof split.pattern?.Regex === "string" && bytes?.type === "ByteLevel" && bytes.use_regex === false && !bytes.add_prefix_space) {
			// Oniguruma's scoped ASCII case flag is used for the published contractions.
			const pattern = split.pattern.Regex.replace(/\(\?i:([A-Za-z'|]+)\)/g, (_, body: string) =>
				`(?:${body.replace(/[A-Za-z]/g, (c) => `[${c.toLowerCase()}${c.toUpperCase()}]`)})`);
			return { regex: new RegExp(pattern, "gu"), prefix: false };
		}
	}
	throw new Error("Unsupported tokenizer pre_tokenizer; expected ByteLevel or isolated Split followed by ByteLevel without its own regex/prefix");
}

function escapeRegex(s: string): string {
	return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

const SINGLE_CHAR_LIMIT = 324;

const TOKENIZER_BIN_MAGIC = "IKTK0002";
const TOKENIZER_BIN_HEADER_BYTES = 32;
const TOKENIZER_BIN_TRAILER_BYTES = 8;
const TOKENIZER_BIN_MAX_VOCAB = 1_000_001;
const TOKENIZER_BIN_MAX_MERGES = 2_000_000;
const TOKENIZER_BIN_MAX_RANK = 0x3fffff;
const TOKENIZER_BIN_MAX_CHARS = 64 * 1024 * 1024;
const TOKENIZER_BIN_MAX_META_BYTES = 16 * 1024 * 1024;
const BIN_FLAG_IGNORE_MERGES = 1 << 0;
const BIN_FLAG_ADD_PREFIX_SPACE = 1 << 1;
const BIN_FLAG_CAN_ENCODE_AFTER_SPECIAL = 1 << 2;
const BIN_FLAG_HAS_SYMBOL_TO_ID = 1 << 3;
const BIN_FLAGS_KNOWN = BIN_FLAG_IGNORE_MERGES | BIN_FLAG_ADD_PREFIX_SPACE | BIN_FLAG_CAN_ENCODE_AFTER_SPECIAL | BIN_FLAG_HAS_SYMBOL_TO_ID;
const HEX64_RE = /^[a-f0-9]{64}$/;
const IS_LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
const FROM_BINARY_BRAND = Symbol("ByteLevelBpeTokenizer.fromBinary");

function checksum64AlignedLE(i32: Int32Array, words: number): [number, number] {
	let h1 = 0x9e3779b1 | 0;
	let h2 = 0x85ebca77 | 0;
	let w = 0;
	const end2 = words - 1;
	for (; w < end2; w += 2) {
		h1 = Math.imul(h1 ^ i32[w]!, 0x85ebca77);
		h1 = (h1 << 13) | (h1 >>> 19);
		h2 = Math.imul(h2 ^ i32[w + 1]!, 0xc2b2ae3d);
		h2 = (h2 << 15) | (h2 >>> 17);
	}
	if (w < words) {
		h1 = Math.imul(h1 ^ i32[w]!, 0x85ebca77);
		h1 = (h1 << 13) | (h1 >>> 19);
	}
	return [h1, h2];
}

function checksum64UnalignedLE(dv: DataView, words: number): [number, number] {
	let h1 = 0x9e3779b1 | 0;
	let h2 = 0x85ebca77 | 0;
	let w = 0;
	const end2 = words - 1;
	for (; w < end2; w += 2) {
		h1 = Math.imul(h1 ^ dv.getInt32(w << 2, true), 0x85ebca77);
		h1 = (h1 << 13) | (h1 >>> 19);
		h2 = Math.imul(h2 ^ dv.getInt32((w + 1) << 2, true), 0xc2b2ae3d);
		h2 = (h2 << 15) | (h2 >>> 17);
	}
	if (w < words) {
		h1 = Math.imul(h1 ^ dv.getInt32(w << 2, true), 0x85ebca77);
		h1 = (h1 << 13) | (h1 >>> 19);
	}
	return [h1, h2];
}

/**
 * Endian- and alignment-independent 64-bit integrity checksum over little-endian 32-bit words.
 * Uses two independent `Math.imul` + rotate lanes and cross-lane Murmur3 avalanche (~3 ms on 8.4 MB in V8).
 */
function checksum64(bytes: Uint8Array, length = bytes.byteLength): [number, number] {
	const words = length >>> 2;
	let [h1, h2] = IS_LITTLE_ENDIAN && (bytes.byteOffset & 3) === 0
		? checksum64AlignedLE(new Int32Array(bytes.buffer, bytes.byteOffset, words), words)
		: checksum64UnalignedLE(new DataView(bytes.buffer, bytes.byteOffset, length), words);
	for (let i = words << 2; i < length; i++) {
		h2 = Math.imul(h2 ^ bytes[i]!, 0x01000193);
		h2 = (h2 << 7) | (h2 >>> 25);
	}
	let lo = (h1 ^ Math.imul(h2, 0x9e3779b1) ^ length) | 0;
	let hi = (h2 ^ Math.imul(h1, 0x85ebca77) ^ (length << 5)) | 0;
	lo = Math.imul(lo ^ (lo >>> 15), 0x85ebca77);
	lo = Math.imul(lo ^ (lo >>> 13), 0xc2b2ae3d);
	lo ^= lo >>> 16;
	hi = Math.imul(hi ^ (hi >>> 15), 0xc2b2ae3d);
	hi = Math.imul(hi ^ (hi >>> 13), 0x27d4eb2f);
	hi ^= hi >>> 16;
	return [lo >>> 0, hi >>> 0];
}

function writeTokenTableLE(
	idToToken: (string | undefined)[],
	vocabSize: number,
	outOffsets: Uint32Array,
	outChars: Uint16Array,
): void {
	let pos = 0;
	for (let id = 0; id < vocabSize; id++) {
		outOffsets[id] = pos;
		const tok = idToToken[id];
		if (tok !== undefined) {
			const n = tok.length;
			for (let j = 0; j < n; j++) outChars[pos++] = tok.charCodeAt(j);
		}
	}
	outOffsets[vocabSize] = pos;
}

function writePackedMergesLE(table: Int32Array, dst: Int32Array, start: number, end: number, w: number): number {
	for (let s = start; s < end; s += 4) {
		const rank1 = table[s + 2]!;
		if (rank1 !== 0) {
			dst[w] = table[s]! | ((rank1 & 0xfff) << 20);
			dst[w + 1] = table[s + 1]! | (((rank1 >>> 12) & 0x3ff) << 20);
			dst[w + 2] = table[s + 3]!;
			w += 3;
		}
	}
	return w;
}

function populateMergeTableFromPacked(
	mergesView: Int32Array,
	mergeCount: number,
	symbolCount: number,
	mergeMask: number,
	mergeSlotMask: number,
	mergeTable: Int32Array,
): number {
	let maxMergeRank = 0;
	for (let i = 0, n = mergeCount * 3; i < n; i += 3) {
		const w0 = mergesView[i]!;
		const w1 = mergesView[i + 1]!;
		const idM = mergesView[i + 2]!;
		if ((w1 >>> 30) !== 0) {
			throw new RangeError(`Invalid tokenizer binary: reserved merge bits set at entry ${i / 3}`);
		}
		const idA = w0 & 0xfffff;
		const idB = w1 & 0xfffff;
		const rank1 = ((w0 >>> 20) & 0xfff) | (((w1 >>> 20) & 0x3ff) << 12);
		if (idA >= symbolCount || idB >= symbolCount || idM < 0 || idM >= symbolCount || rank1 < 1 || rank1 > TOKENIZER_BIN_MAX_RANK) {
			throw new RangeError(`Invalid tokenizer binary: merge symbol out of range at entry ${i / 3}`);
		}
		if (rank1 > maxMergeRank) maxMergeRank = rank1;
		let slot = ((Math.imul(idA, 0x9e3779b1) ^ Math.imul(idB, 0x85ebca6b)) & mergeMask) << 2;
		while (true) {
			if (mergeTable[slot + 2] === 0) {
				mergeTable[slot] = idA;
				mergeTable[slot + 1] = idB;
				mergeTable[slot + 2] = rank1;
				mergeTable[slot + 3] = idM;
				break;
			}
			if (mergeTable[slot] === idA && mergeTable[slot + 1] === idB) {
				throw new Error(`Invalid tokenizer binary: duplicate merge pair at entry ${i / 3}`);
			}
			slot = (slot + 4) & mergeSlotMask;
		}
	}
	return maxMergeRank;
}

function align4(n: number): number {
	return (n + 3) & ~3;
}

function readInt32ArrayLE(src: Uint8Array, byteOffset: number, count: number): Int32Array {
	const out = new Int32Array(count);
	const byteLen = count * 4;
	if (IS_LITTLE_ENDIAN) {
		new Uint8Array(out.buffer).set(src.subarray(byteOffset, byteOffset + byteLen));
		return out;
	}
	const dv = new DataView(src.buffer, src.byteOffset + byteOffset, byteLen);
	for (let i = 0; i < count; i++) out[i] = dv.getInt32(i * 4, true);
	return out;
}

function readUint32ArrayLE(src: Uint8Array, byteOffset: number, count: number): Uint32Array {
	const out = new Uint32Array(count);
	const byteLen = count * 4;
	if (IS_LITTLE_ENDIAN) {
		new Uint8Array(out.buffer).set(src.subarray(byteOffset, byteOffset + byteLen));
		return out;
	}
	const dv = new DataView(src.buffer, src.byteOffset + byteOffset, byteLen);
	for (let i = 0; i < count; i++) out[i] = dv.getUint32(i * 4, true);
	return out;
}

function readUint16ArrayLE(src: Uint8Array, byteOffset: number, count: number): Uint16Array {
	const out = new Uint16Array(count);
	const byteLen = count * 2;
	if (IS_LITTLE_ENDIAN) {
		new Uint8Array(out.buffer).set(src.subarray(byteOffset, byteOffset + byteLen));
		return out;
	}
	const dv = new DataView(src.buffer, src.byteOffset + byteOffset, byteLen);
	for (let i = 0; i < count; i++) out[i] = dv.getUint16(i * 2, true);
	return out;
}

function writeTypedArrayLE(dst: Uint8Array, byteOffset: number, arr: Int32Array | Uint32Array | Uint16Array): void {
	if (IS_LITTLE_ENDIAN) {
		dst.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), byteOffset);
		return;
	}
	const dv = new DataView(dst.buffer, dst.byteOffset + byteOffset, arr.byteLength);
	if (arr instanceof Uint16Array) {
		for (let i = 0; i < arr.length; i++) dv.setUint16(i * 2, arr[i]!, true);
	} else if (arr instanceof Uint32Array) {
		for (let i = 0; i < arr.length; i++) dv.setUint32(i * 4, arr[i]!, true);
	} else {
		for (let i = 0; i < arr.length; i++) dv.setInt32(i * 4, arr[i]!, true);
	}
}

interface TokenizerBinaryMeta {
	sourceSha256?: string;
	bosId: number | null;
	eosId: number | null;
	preTokenPattern: string | null;
	addedTokens: [string, number][];
	addedIds: number[];
	specialIds: number[];
	ignoreMergesEntries?: [string, number][];
}

interface DecodedTokenizerBinary {
	vocabSize: number;
	bosId: number | null;
	eosId: number | null;
	addedTokenToId: Map<string, number>;
	addedIds: Set<number>;
	specialIds: Set<number>;
	specialMask: Uint8Array;
	specialSplitRe: RegExp | null;
	canEncodeAfterSpecialBoundary: boolean;
	addPrefixSpace: boolean;
	preTokenRegex: RegExp | null;
	ignoreMerges: boolean;
	ignoreMergesMap: Map<string, number> | null;
	lazyTokenOffsets: Uint32Array;
	lazyTokenChars: Uint16Array;
	byteIds: Int32Array;
	symbolToId: Int32Array | undefined;
	mergeCount: number;
	maxMergeRank: number;
	mergeMask: number;
	mergeSlotMask: number;
	mergeTable: Int32Array;
}

export class ByteLevelBpeTokenizer {
	readonly vocabSize: number;
	readonly specialIds: ReadonlySet<number>;
	readonly bosId: number | null;
	readonly eosId: number | null;

	private readonly addedTokenToId = new Map<string, number>();
	/** Direct `ignore_merges` lookup uses a private vocabulary snapshot, a Map for aliases/overrides, or a lazily built flat Int32Array hash table on binary loads. */
	private readonly ignoreMergesVocab: Record<string, number> | null = null;
	private readonly ignoreMergesMap: Map<string, number> | null = null;
	private ignoreMergesHash: Int32Array | null = null;
	private ignoreMergesHashMask = 0;
	private readonly lazyTokenOffsets: Uint32Array | null = null;
	private readonly lazyTokenChars: Uint16Array | null = null;
	private readonly idToToken: (string | undefined)[];
	private readonly idToBytes: (Uint8Array | undefined)[];
	private readonly idToText: (string | null | undefined)[];
	private readonly specialMask: Uint8Array;
	private readonly addedIds: ReadonlySet<number>;
	readonly canEncodeAfterSpecialBoundary: boolean;
	private readonly byteIds = new Int32Array(256);
	private readonly symbolToId: Int32Array | undefined;
	private readonly hasMerges: boolean;
	private readonly mergeCount: number;
	private readonly maxMergeRank: number;
	private readonly mergeMask: number;
	private readonly mergeSlotMask: number;
	/** Interleaved open-addressing table: `[keyA, keyB, rank + 1, out]` per slot (0 rank = empty). */
	private readonly mergeTable: Int32Array;
	private readonly shortBytes = new Uint8Array(64);
	private readonly shortIds = new Int32Array(64);
	private readonly pieceCache = new Map<string, number | number[]>();
	private readonly specialSplitRe: RegExp | null;
	private readonly addPrefixSpace: boolean;
	private readonly preTokenRegex: RegExp | null;
	private readonly ignoreMerges: boolean;

	constructor(json: HfTokenizerJson) {
		const binaryState = (json as unknown as { [FROM_BINARY_BRAND]?: DecodedTokenizerBinary } | null)?.[FROM_BINARY_BRAND];
		if (binaryState) {
			this.vocabSize = binaryState.vocabSize;
			this.bosId = binaryState.bosId;
			this.eosId = binaryState.eosId;
			this.addedTokenToId = binaryState.addedTokenToId;
			this.addedIds = binaryState.addedIds;
			this.specialIds = binaryState.specialIds;
			this.specialMask = binaryState.specialMask;
			this.specialSplitRe = binaryState.specialSplitRe;
			this.canEncodeAfterSpecialBoundary = binaryState.canEncodeAfterSpecialBoundary;
			this.addPrefixSpace = binaryState.addPrefixSpace;
			this.preTokenRegex = binaryState.preTokenRegex;
			this.ignoreMerges = binaryState.ignoreMerges;
			this.ignoreMergesMap = binaryState.ignoreMergesMap;
			this.lazyTokenOffsets = binaryState.lazyTokenOffsets;
			this.lazyTokenChars = binaryState.lazyTokenChars;
			this.idToToken = new Array<string | undefined>(binaryState.vocabSize);
			this.idToBytes = new Array<Uint8Array | undefined>(binaryState.vocabSize);
			this.idToText = new Array<string | null | undefined>(binaryState.vocabSize);
			for (const id of binaryState.addedIds) {
				this.idToText[id] = this.tokenString(id);
			}
			this.byteIds.set(binaryState.byteIds);
			this.symbolToId = binaryState.symbolToId;
			this.mergeCount = binaryState.mergeCount;
			this.maxMergeRank = binaryState.maxMergeRank;
			this.hasMerges = binaryState.mergeCount > 0;
			this.mergeMask = binaryState.mergeMask;
			this.mergeSlotMask = binaryState.mergeSlotMask;
			this.mergeTable = binaryState.mergeTable;
			return;
		}
		if (!json || typeof json !== "object" || !json.model || !json.model.vocab) {
			throw new Error("Invalid tokenizer.json: missing model.vocab");
		}
		if ((json.model.type && json.model.type !== "BPE") || json.normalizer != null || (json.post_processor && json.post_processor.type !== "ByteLevel") || (json.decoder && json.decoder.type !== "ByteLevel") || json.model.dropout || json.model.continuing_subword_prefix || json.model.end_of_word_suffix || json.model.byte_fallback) {
			throw new Error("Unsupported tokenizer model, normalization or decoder settings");
		}
		const pre = preTokenizer(json);
		this.preTokenRegex = pre.regex;
		this.ignoreMerges = !!json.model.ignore_merges;
		// Own the validated vocabulary so edits to the caller’s JSON cannot change encoding.
		const inputVocab = json.model.vocab;
		const vocab: Record<string, number> = Object.create(null);
		// Snapshot all own enumerable string entries before validation (matching Object.entries accessor semantics without 200k pair allocations).
		const vocabKeys = Object.getOwnPropertyNames(inputVocab);
		const propIsEnum = Object.prototype.propertyIsEnumerable.bind(inputVocab);
		const rawLen = vocabKeys.length;
		let vocabCount = 0;
		for (let i = 0; i < rawLen; i++) {
			const tok = vocabKeys[i]!;
			if (!propIsEnum(tok)) continue;
			const id = inputVocab[tok]!;
			vocab[tok] = id;
			vocabKeys[vocabCount] = tok;
			vocabCount++;
		}
		let maxId = -1;
		let aliases = false;
		let hasHighVocabId = false;
		const idToToken = new Array<string>(vocabCount).fill("");
		for (let i = 0; i < vocabCount; i++) {
			const tok = vocabKeys[i]!;
			const id = vocab[tok]!;
			if (!Number.isInteger(id) || id < 0 || id > 1_000_000) throw new RangeError(`Invalid vocab id for ${tok}`);
			if (id > maxId) maxId = id;
			if (tok === "") aliases = true;
			if (id < vocabCount) {
				if (idToToken[id] !== "") aliases = true;
				idToToken[id] = tok;
			} else {
				hasHighVocabId = true;
			}
		}
		const specialSet = new Set<number>();
		const addedSet = new Set<number>();
		const specialStrings: string[] = [];
		let addedOverridesVocab = false;
		for (const added of json.added_tokens ?? []) {
			if (!Number.isInteger(added.id) || added.id < 0 || added.id > 1_000_000 || typeof added.content !== "string" || !added.content || added.single_word || added.lstrip || added.rstrip) throw new Error("Unsupported or invalid added token");
			const prevAdded = this.addedTokenToId.get(added.content);
			if (prevAdded !== undefined && prevAdded !== added.id) addedOverridesVocab = true;
			if (Object.hasOwn(vocab, added.content) && vocab[added.content] !== added.id) addedOverridesVocab = true;
			this.addedTokenToId.set(added.content, added.id);
			if (added.id > maxId) maxId = added.id;
			addedSet.add(added.id);
			if (added.special) specialSet.add(added.id);
			if (added.content.length > 0) specialStrings.push(added.content);
		}
		this.vocabSize = maxId + 1;
		if (idToToken.length !== this.vocabSize) {
			const prevLen = idToToken.length;
			idToToken.length = this.vocabSize;
			if (this.vocabSize > prevLen) idToToken.fill("", prevLen);
		}
		if (hasHighVocabId) {
			for (let i = 0; i < vocabCount; i++) {
				const id = vocab[vocabKeys[i]!]!;
				if (id >= vocabCount) {
					if (idToToken[id] !== "") aliases = true;
					idToToken[id] = vocabKeys[i]!;
				}
			}
		}
		this.idToToken = idToToken;
		this.idToBytes = new Array<Uint8Array | undefined>(this.vocabSize);
		this.idToText = new Array<string | null | undefined>(this.vocabSize).fill(undefined);
		this.specialMask = new Uint8Array(this.vocabSize);
		for (const id of specialSet) this.specialMask[id] = 1;
		if (!addedOverridesVocab) {
			for (const [tok, id] of this.addedTokenToId) {
				const existing = idToToken[id]!;
				if ((existing !== "" && existing !== tok) || tok === "") aliases = true;
				idToToken[id] = tok;
			}
		}
		let fullMap: Map<string, number> | null = null;
		let symbolIds: Map<string, number> | null = null;
		if (aliases || addedOverridesVocab) {
			fullMap = new Map<string, number>();
			for (let i = 0; i < vocabCount; i++) fullMap.set(vocabKeys[i]!, vocab[vocabKeys[i]!]!);
			for (const [tok, id] of this.addedTokenToId) fullMap.set(tok, id);
			idToToken.fill("");
			aliases = false;
			for (const [tok, id] of fullMap) {
				if (idToToken[id] !== "" || tok === "") aliases = true;
				idToToken[id] = tok;
			}
			// Distinct symbols may share an output ID, but must remain distinct during BPE.
			symbolIds = fullMap;
			if (aliases) {
				symbolIds = new Map<string, number>();
				this.symbolToId = new Int32Array(fullMap.size);
				for (const [tok, id] of fullMap) {
					const symbol = symbolIds.size;
					symbolIds.set(tok, symbol);
					this.symbolToId[symbol] = id;
				}
			}
			if (this.ignoreMerges) this.ignoreMergesMap = fullMap;
		} else if (this.ignoreMerges) {
			this.ignoreMergesVocab = vocab;
		}
		for (const id of addedSet) this.idToText[id] = idToToken[id]!;
		this.addedIds = addedSet;
		this.specialIds = specialSet;

		const hasAdded = this.addedTokenToId.size > 0;
		const singleCharId = !symbolIds ? new Int32Array(SINGLE_CHAR_LIMIT).fill(-1) : null;
		if (singleCharId) {
			for (let c = 0; c < SINGLE_CHAR_LIMIT; c++) {
				const ch = String.fromCharCode(c);
				const v = vocab[ch];
				if (typeof v === "number") {
					singleCharId[c] = v;
				} else if (hasAdded) {
					const av = this.addedTokenToId.get(ch);
					if (av !== undefined) singleCharId[c] = av;
				}
			}
		}
		for (let b = 0; b < 256; b++) {
			const ch = BYTE_TO_CHAR[b]!;
			const id = singleCharId ? singleCharId[ch.charCodeAt(0)]! : (symbolIds!.get(ch) ?? -1);
			if (id === -1) throw new Error("ByteLevel vocabulary must contain all 256 byte symbols");
			this.byteIds[b] = id;
		}

		const merges = json.model.merges ?? [];
		if (!Array.isArray(merges)) throw new Error("Tokenizer merges must be an array");
		this.hasMerges = merges.length > 0;
		this.maxMergeRank = merges.length;
		let cap = 1;
		if (merges.length > 0) {
			cap = 16;
			while (cap < merges.length * 2) cap <<= 1;
		}
		this.mergeMask = cap - 1;
		this.mergeSlotMask = cap * 4 - 1;
		const table = new Int32Array(cap * 4);
		this.mergeTable = table;
		let mergeCanEmitSpecial = false;
		let uniqueMerges = 0;
		const symbolToId = this.symbolToId;
		const specialMask = this.specialMask;
		const addedTokenToId = this.addedTokenToId;
		const fastDirectLookup = !symbolIds;
		for (let i = 0; i < merges.length; i++) {
			const m = merges[i];
			let a: string;
			let b: string;
			if (typeof m === "string") {
				const sp = m.indexOf(" ");
				if (sp <= 0 || sp >= m.length - 1 || m.indexOf(" ", sp + 1) !== -1) {
					throw new Error(`Invalid tokenizer merge at rank ${i}`);
				}
				a = m.slice(0, sp);
				b = m.slice(sp + 1);
			} else if (Array.isArray(m) && m.length === 2 && typeof m[0] === "string" && m[0].length > 0 && typeof m[1] === "string" && m[1].length > 0) {
				a = m[0];
				b = m[1];
			} else {
				throw new Error(`Invalid tokenizer merge at rank ${i}`);
			}
			let idA: number | undefined;
			let idB: number | undefined;
			let idM: number | undefined;
			if (fastDirectLookup) {
				if (a.length === 1) {
					const cc = a.charCodeAt(0);
					if (cc < SINGLE_CHAR_LIMIT) {
						const sc = singleCharId![cc]!;
						if (sc !== -1) idA = sc;
					}
				}
				if (idA === undefined) {
					const v = vocab[a];
					idA = typeof v === "number" ? v : (hasAdded ? addedTokenToId.get(a) : undefined);
				}
				if (b.length === 1) {
					const cc = b.charCodeAt(0);
					if (cc < SINGLE_CHAR_LIMIT) {
						const sc = singleCharId![cc]!;
						if (sc !== -1) idB = sc;
					}
				}
				if (idB === undefined) {
					const v = vocab[b];
					idB = typeof v === "number" ? v : (hasAdded ? addedTokenToId.get(b) : undefined);
				}
				if (idA !== undefined && idB !== undefined) {
					const ab = a + b;
					const v = vocab[ab];
					idM = typeof v === "number" ? v : (hasAdded ? addedTokenToId.get(ab) : undefined);
				}
			} else {
				idA = symbolIds!.get(a);
				idB = symbolIds!.get(b);
				if (idA !== undefined && idB !== undefined) idM = symbolIds!.get(a + b);
			}
			if (idA === undefined || idB === undefined || idM === undefined) {
				throw new Error(`Invalid tokenizer merge at rank ${i}`);
			}
			let slot = ((Math.imul(idA, 0x9e3779b1) ^ Math.imul(idB, 0x85ebca6b)) & this.mergeMask) << 2;
			while (true) {
				if (table[slot + 2] === 0) {
					table[slot] = idA;
					table[slot + 1] = idB;
					table[slot + 2] = i + 1;
					table[slot + 3] = idM;
					uniqueMerges++;
					const outId = symbolToId ? symbolToId[idM]! : idM;
					if (specialMask[outId] === 1) mergeCanEmitSpecial = true;
					break;
				}
				if (table[slot] === idA && table[slot + 1] === idB) break;
				slot = (slot + 4) & this.mergeSlotMask;
			}
		}
		this.mergeCount = uniqueMerges;

		// Longest special token first so overlapping delimiters match greedily.
		specialStrings.sort((a, b) => b.length - a.length);
		this.specialSplitRe = specialStrings.length > 0
			? new RegExp(`(${specialStrings.map(escapeRegex).join("|")})`, "g")
			: null;
		this.addPrefixSpace = pre.prefix;
		// Check whether plain BPE can ever emit a special ID or any added token's suffix can fuse into another added token.
		let plainCanEmitSpecial = mergeCanEmitSpecial;
		if (!plainCanEmitSpecial && this.ignoreMerges && specialSet.size > 0) {
			const strictUtf8 = new TextDecoder("utf-8", { fatal: true });
			const checkSpecialKey = (key: string): boolean => {
				const raw: number[] = [];
				for (const ch of key) {
					const b = CHAR_TO_BYTE.get(ch);
					if (b === undefined) return false;
					raw.push(b);
				}
				if (raw.length !== [...key].length) return false;
				let text: string;
				try {
					text = strictUtf8.decode(Uint8Array.from(raw));
				} catch {
					return false;
				}
				return !specialStrings.some((s) => text.includes(s));
			};
			if (fullMap) {
				for (const [key, id] of fullMap) {
					if (specialMask[id] === 1 && checkSpecialKey(key)) {
						plainCanEmitSpecial = true;
						break;
					}
				}
			} else {
				for (const id of specialSet) {
					const key = idToToken[id]!;
					if (checkSpecialKey(key)) {
						plainCanEmitSpecial = true;
						break;
					}
				}
			}
		}
		if (!plainCanEmitSpecial) {
			for (let b = 0; b < 256; b++) {
				const sym = this.byteIds[b]!;
				const outId = symbolToId ? symbolToId[sym]! : sym;
				if (specialMask[outId] === 1) {
					plainCanEmitSpecial = true;
					break;
				}
			}
		}
		let overlappingAdded = false;
		if (!plainCanEmitSpecial && specialStrings.length > 0) {
			outer: for (let i = 0; i < specialStrings.length; i++) {
				const a = specialStrings[i]!;
				for (let j = 0; j < specialStrings.length; j++) {
					const b = specialStrings[j]!;
					if (i !== j && (b.includes(a) || a.includes(b))) {
						overlappingAdded = true;
						break outer;
					}
					const maxOverlap = Math.min(a.length, b.length) - (i === j ? 1 : 0);
					for (let k = 1; k <= maxOverlap; k++) {
						if (b.startsWith(a.slice(a.length - k))) {
							overlappingAdded = true;
							break outer;
						}
					}
				}
			}
		}
		this.canEncodeAfterSpecialBoundary = !plainCanEmitSpecial && !overlappingAdded && specialStrings.length > 0;

		const findSpecial = (candidates: string[]) => {
			for (const c of candidates) {
				const id = fullMap
					? fullMap.get(c)
					: (addedTokenToId.get(c) ?? (Object.hasOwn(vocab, c) ? vocab[c] : undefined));
				if (id !== undefined) return id;
			}
			return null;
		};
		this.bosId = findSpecial(["<|bos|>", "<|begin_of_text|>", "<s>", "<|im_start|>"]);
		this.eosId = findSpecial(["<|content_model_end_sampling|>", "<|eos|>", "<|end_of_text|>", "<|endoftext|>", "</s>", "<|im_end|>"]);
	}

	/**
	 * Serialize this compiled tokenizer into a self-verifying, compact binary (`IKTK0002`).
	 * Persisting this binary (keyed by the manifest's `tokenizer.sha256`) lets reloads skip
	 * 26 MB UTF-8 decode, `JSON.parse`, and 424K string merge lookups with zero idle RAM retention.
	 */
	toBinary(opts?: { sourceSha256?: string }): Uint8Array {
		if (opts?.sourceSha256 !== undefined && !HEX64_RE.test(opts.sourceSha256)) {
			throw new RangeError("Invalid sourceSha256 for tokenizer binary");
		}
		const vocabSize = this.vocabSize;
		const symbolToId = this.symbolToId;
		const symbolCount = symbolToId ? symbolToId.length : vocabSize;
		const mergeCount = this.mergeCount;
		if (vocabSize < 1 || vocabSize > TOKENIZER_BIN_MAX_VOCAB || symbolCount < 1 || symbolCount > TOKENIZER_BIN_MAX_VOCAB) {
			throw new RangeError("Tokenizer vocabulary exceeds binary format limit");
		}
		if (mergeCount > TOKENIZER_BIN_MAX_MERGES) {
			throw new RangeError("Tokenizer merges exceed binary format limit");
		}

		const hasLazyTokens = this.lazyTokenOffsets !== null && this.lazyTokenChars !== null;
		let totalChars = 0;
		if (hasLazyTokens) {
			totalChars = this.lazyTokenChars!.length;
		} else {
			const idToToken = this.idToToken;
			for (let id = 0; id < vocabSize; id++) {
				const tok = idToToken[id];
				if (tok !== undefined) totalChars += tok.length;
			}
		}
		if (totalChars > TOKENIZER_BIN_MAX_CHARS) {
			throw new RangeError("Tokenizer strings exceed binary format limit");
		}

		const meta: TokenizerBinaryMeta = {
			...(opts?.sourceSha256 !== undefined ? { sourceSha256: opts.sourceSha256 } : {}),
			bosId: this.bosId,
			eosId: this.eosId,
			preTokenPattern: this.preTokenRegex ? this.preTokenRegex.source : null,
			addedTokens: [...this.addedTokenToId.entries()],
			addedIds: [...this.addedIds],
			specialIds: [...this.specialIds],
			...(this.ignoreMergesMap ? { ignoreMergesEntries: [...this.ignoreMergesMap.entries()] } : {}),
		};
		const metaBytes = UTF8_ENC.encode(JSON.stringify(meta));
		if (metaBytes.byteLength > TOKENIZER_BIN_MAX_META_BYTES) {
			throw new RangeError("Tokenizer binary metadata exceeds size limit");
		}
		const metaPadded = align4(metaBytes.byteLength);
		const byteIdsBytes = 256 * 4;
		const symbolToIdBytes = symbolToId ? symbolCount * 4 : 0;
		const offsetsBytes = (vocabSize + 1) * 4;
		const charsPadded = align4(totalChars * 2);
		const mergesBytes = mergeCount * 12;
		const totalBytes =
			TOKENIZER_BIN_HEADER_BYTES +
			metaPadded +
			byteIdsBytes +
			symbolToIdBytes +
			offsetsBytes +
			charsPadded +
			mergesBytes +
			TOKENIZER_BIN_TRAILER_BYTES;

		const out = new Uint8Array(totalBytes);
		const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
		for (let i = 0; i < 8; i++) out[i] = TOKENIZER_BIN_MAGIC.charCodeAt(i);
		let flags = 0;
		if (this.ignoreMerges) flags |= BIN_FLAG_IGNORE_MERGES;
		if (this.addPrefixSpace) flags |= BIN_FLAG_ADD_PREFIX_SPACE;
		if (this.canEncodeAfterSpecialBoundary) flags |= BIN_FLAG_CAN_ENCODE_AFTER_SPECIAL;
		if (symbolToId) flags |= BIN_FLAG_HAS_SYMBOL_TO_ID;
		dv.setUint32(8, flags, true);
		dv.setUint32(12, vocabSize, true);
		dv.setUint32(16, symbolCount, true);
		dv.setUint32(20, mergeCount, true);
		dv.setUint32(24, totalChars, true);
		dv.setUint32(28, metaBytes.byteLength, true);

		let off = TOKENIZER_BIN_HEADER_BYTES;
		out.set(metaBytes, off);
		off += metaPadded;
		writeTypedArrayLE(out, off, this.byteIds);
		off += byteIdsBytes;
		if (symbolToId) {
			writeTypedArrayLE(out, off, symbolToId);
			off += symbolToIdBytes;
		}
		if (hasLazyTokens) {
			writeTypedArrayLE(out, off, this.lazyTokenOffsets!);
			off += offsetsBytes;
			writeTypedArrayLE(out, off, this.lazyTokenChars!);
			off += charsPadded;
		} else if (IS_LITTLE_ENDIAN) {
			writeTokenTableLE(
				this.idToToken,
				vocabSize,
				new Uint32Array(out.buffer, out.byteOffset + off, vocabSize + 1),
				new Uint16Array(out.buffer, out.byteOffset + off + offsetsBytes, totalChars),
			);
			off += offsetsBytes + charsPadded;
		} else {
			const idToToken = this.idToToken;
			const charBase = off + offsetsBytes;
			let pos = 0;
			for (let id = 0; id < vocabSize; id++) {
				dv.setUint32(off + id * 4, pos, true);
				const tok = idToToken[id];
				if (tok !== undefined) {
					const n = tok.length;
					for (let j = 0; j < n; j++) {
						dv.setUint16(charBase + pos * 2, tok.charCodeAt(j), true);
						pos++;
					}
				}
			}
			dv.setUint32(off + vocabSize * 4, pos, true);
			off += offsetsBytes + charsPadded;
		}
		if (mergeCount > 0) {
			let table = this.mergeTable;
			let cap = 16;
			while (cap < mergeCount * 2) cap <<= 1;
			if (table.length !== cap * 4 || this.maxMergeRank > TOKENIZER_BIN_MAX_RANK) {
				const slots: number[] = [];
				for (let s = 0; s < table.length; s += 4) {
					if (table[s + 2] !== 0) slots.push(s);
				}
				slots.sort((a, b) => table[a + 2]! - table[b + 2]!);
				const normalized = new Int32Array(cap * 4);
				for (let rank = 0; rank < slots.length; rank++) {
					const s = slots[rank]!;
					const a = table[s]!;
					const b = table[s + 1]!;
					let slot = ((Math.imul(a, 0x9e3779b1) ^ Math.imul(b, 0x85ebca6b)) & (cap - 1)) << 2;
					while (normalized[slot + 2] !== 0) slot = (slot + 4) & (normalized.length - 1);
					normalized[slot] = a;
					normalized[slot + 1] = b;
					normalized[slot + 2] = rank + 1;
					normalized[slot + 3] = table[s + 3]!;
				}
				table = normalized;
			}
			// Start at a cluster boundary so a cluster that wraps past slot zero
			// gets reinserted in its original probe order.
			let start = table.length;
			while (table[start - 2] !== 0) start -= 4;
			if (IS_LITTLE_ENDIAN) {
				const dst = new Int32Array(out.buffer, out.byteOffset + off, mergeCount * 3);
				const w = writePackedMergesLE(table, dst, start, table.length, 0);
				writePackedMergesLE(table, dst, 0, start, w);
			} else {
				let bytePos = off;
				for (let i = 0; i < table.length; i += 4) {
					const s = (start + i) & (table.length - 1);
					const rank1 = table[s + 2]!;
					if (rank1 !== 0) {
						dv.setInt32(bytePos, table[s]! | ((rank1 & 0xfff) << 20), true);
						dv.setInt32(bytePos + 4, table[s + 1]! | (((rank1 >>> 12) & 0x3ff) << 20), true);
						dv.setInt32(bytePos + 8, table[s + 3]!, true);
						bytePos += 12;
					}
				}
			}
			off += mergesBytes;
		}
		const [cLo, cHi] = checksum64(out, off);
		dv.setUint32(off, cLo, true);
		dv.setUint32(off + 4, cHi, true);
		return out;
	}

	/**
	 * Reconstruct a `ByteLevelBpeTokenizer` from a compiled binary produced by `toBinary()`.
	 * Verifies magic, 64-bit checksum, optional `expectedSourceSha256`, and all bounds/invariants
	 * fail-closed so corrupt or stale cache entries cleanly trigger a fallback to `tokenizer.json`.
	 */
	static fromBinary(bytes: Uint8Array, opts?: { expectedSourceSha256?: string }): ByteLevelBpeTokenizer {
		if (!(bytes instanceof Uint8Array) || bytes.byteLength < TOKENIZER_BIN_HEADER_BYTES + TOKENIZER_BIN_TRAILER_BYTES) {
			throw new Error("Invalid tokenizer binary: truncated header");
		}
		for (let i = 0; i < 8; i++) {
			if (bytes[i] !== TOKENIZER_BIN_MAGIC.charCodeAt(i)) {
				throw new Error("Invalid tokenizer binary: bad magic or version");
			}
		}
		const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
		const payloadEnd = bytes.byteLength - TOKENIZER_BIN_TRAILER_BYTES;
		const expectedLo = dv.getUint32(payloadEnd, true);
		const expectedHi = dv.getUint32(payloadEnd + 4, true);
		const [actualLo, actualHi] = checksum64(bytes, payloadEnd);
		if (actualLo !== expectedLo || actualHi !== expectedHi) {
			throw new Error("Invalid tokenizer binary: checksum mismatch");
		}
		const flags = dv.getUint32(8, true);
		if ((flags & ~BIN_FLAGS_KNOWN) !== 0) {
			throw new Error("Invalid tokenizer binary: unsupported flags");
		}
		const ignoreMerges = (flags & BIN_FLAG_IGNORE_MERGES) !== 0;
		const addPrefixSpace = (flags & BIN_FLAG_ADD_PREFIX_SPACE) !== 0;
		const canEncodeAfterSpecialBoundary = (flags & BIN_FLAG_CAN_ENCODE_AFTER_SPECIAL) !== 0;
		const hasSymbolToId = (flags & BIN_FLAG_HAS_SYMBOL_TO_ID) !== 0;
		const vocabSize = dv.getUint32(12, true);
		const symbolCount = dv.getUint32(16, true);
		const mergeCount = dv.getUint32(20, true);
		const totalTokenChars = dv.getUint32(24, true);
		const metaByteLength = dv.getUint32(28, true);
		if (vocabSize < 1 || vocabSize > TOKENIZER_BIN_MAX_VOCAB) {
			throw new RangeError("Invalid tokenizer binary: vocabSize out of range");
		}
		if (symbolCount < 1 || symbolCount > TOKENIZER_BIN_MAX_VOCAB || (!hasSymbolToId && symbolCount !== vocabSize)) {
			throw new RangeError("Invalid tokenizer binary: symbolCount out of range");
		}
		if (mergeCount > TOKENIZER_BIN_MAX_MERGES) {
			throw new RangeError("Invalid tokenizer binary: mergeCount out of range");
		}
		if (totalTokenChars > TOKENIZER_BIN_MAX_CHARS) {
			throw new RangeError("Invalid tokenizer binary: totalTokenChars out of range");
		}
		if (metaByteLength < 2 || metaByteLength > TOKENIZER_BIN_MAX_META_BYTES) {
			throw new RangeError("Invalid tokenizer binary: metadata length out of range");
		}
		const metaPadded = align4(metaByteLength);
		const byteIdsBytes = 256 * 4;
		const symbolToIdBytes = hasSymbolToId ? symbolCount * 4 : 0;
		const offsetsBytes = (vocabSize + 1) * 4;
		const charsByteLen = totalTokenChars * 2;
		const charsPadded = align4(charsByteLen);
		const mergesBytes = mergeCount * 12;
		const expectedTotal =
			TOKENIZER_BIN_HEADER_BYTES +
			metaPadded +
			byteIdsBytes +
			symbolToIdBytes +
			offsetsBytes +
			charsPadded +
			mergesBytes +
			TOKENIZER_BIN_TRAILER_BYTES;
		if (bytes.byteLength !== expectedTotal) {
			throw new Error("Invalid tokenizer binary: length mismatch");
		}

		let off = TOKENIZER_BIN_HEADER_BYTES;
		let meta: TokenizerBinaryMeta;
		try {
			meta = JSON.parse(UTF8_STRICT_DEC.decode(bytes.subarray(off, off + metaByteLength))) as TokenizerBinaryMeta;
		} catch {
			throw new Error("Invalid tokenizer binary: corrupt metadata JSON");
		}
		if (!meta || typeof meta !== "object" || Array.isArray(meta)) {
			throw new Error("Invalid tokenizer binary: invalid metadata object");
		}
		if (meta.sourceSha256 !== undefined && (typeof meta.sourceSha256 !== "string" || !HEX64_RE.test(meta.sourceSha256))) {
			throw new Error("Invalid tokenizer binary: invalid sourceSha256");
		}
		if (opts?.expectedSourceSha256 !== undefined && meta.sourceSha256 !== opts.expectedSourceSha256) {
			throw new Error("Invalid tokenizer binary: sourceSha256 mismatch");
		}
		const checkOptionalId = (v: unknown, name: string): number | null => {
			if (v === null) return null;
			if (typeof v !== "number" || !Number.isInteger(v) || v < 0 || v >= vocabSize) {
				throw new RangeError(`Invalid tokenizer binary: invalid ${name}`);
			}
			return v;
		};
		const bosId = checkOptionalId(meta.bosId, "bosId");
		const eosId = checkOptionalId(meta.eosId, "eosId");
		let preTokenRegex: RegExp | null = null;
		if (meta.preTokenPattern !== null) {
			if (typeof meta.preTokenPattern !== "string") {
				throw new Error("Invalid tokenizer binary: invalid preTokenPattern");
			}
			preTokenRegex = meta.preTokenPattern === PRE_TOK_RE.source ? PRE_TOK_RE : new RegExp(meta.preTokenPattern, "gu");
		}
		if (!Array.isArray(meta.addedTokens) || !Array.isArray(meta.addedIds) || !Array.isArray(meta.specialIds)) {
			throw new Error("Invalid tokenizer binary: missing added token metadata");
		}
		const addedTokenToId = new Map<string, number>();
		const specialStrings: string[] = [];
		for (const entry of meta.addedTokens) {
			if (!Array.isArray(entry) || entry.length !== 2 || typeof entry[0] !== "string" || entry[0].length === 0 || !Number.isInteger(entry[1]) || entry[1] < 0 || entry[1] >= vocabSize) {
				throw new Error("Invalid tokenizer binary: invalid addedTokens entry");
			}
			addedTokenToId.set(entry[0], entry[1]);
			specialStrings.push(entry[0]);
		}
		const addedIds = new Set<number>();
		for (const id of meta.addedIds) {
			if (!Number.isInteger(id) || id < 0 || id >= vocabSize) throw new RangeError("Invalid tokenizer binary: invalid addedId");
			addedIds.add(id);
		}
		const specialIds = new Set<number>();
		const specialMask = new Uint8Array(vocabSize);
		for (const id of meta.specialIds) {
			if (!Number.isInteger(id) || id < 0 || id >= vocabSize) throw new RangeError("Invalid tokenizer binary: invalid specialId");
			specialIds.add(id);
			specialMask[id] = 1;
		}
		let ignoreMergesMap: Map<string, number> | null = null;
		if (meta.ignoreMergesEntries !== undefined) {
			if (!Array.isArray(meta.ignoreMergesEntries)) {
				throw new Error("Invalid tokenizer binary: invalid ignoreMergesEntries");
			}
			ignoreMergesMap = new Map<string, number>();
			for (const entry of meta.ignoreMergesEntries) {
				if (!Array.isArray(entry) || entry.length !== 2 || typeof entry[0] !== "string" || !Number.isInteger(entry[1]) || entry[1] < 0 || entry[1] >= vocabSize) {
					throw new Error("Invalid tokenizer binary: invalid ignoreMergesEntries item");
				}
				ignoreMergesMap.set(entry[0], entry[1]);
			}
		}
		specialStrings.sort((a, b) => b.length - a.length);
		const specialSplitRe = specialStrings.length > 0
			? new RegExp(`(${specialStrings.map(escapeRegex).join("|")})`, "g")
			: null;
		off += metaPadded;

		const byteIds = readInt32ArrayLE(bytes, off, 256);
		for (let b = 0; b < 256; b++) {
			const id = byteIds[b]!;
			if (id < 0 || id >= symbolCount) throw new RangeError("Invalid tokenizer binary: byteId out of range");
		}
		off += byteIdsBytes;

		let symbolToId: Int32Array | undefined;
		if (hasSymbolToId) {
			symbolToId = readInt32ArrayLE(bytes, off, symbolCount);
			for (let s = 0; s < symbolCount; s++) {
				const outId = symbolToId[s]!;
				if (outId < 0 || outId >= vocabSize) throw new RangeError("Invalid tokenizer binary: symbolToId out of range");
			}
			off += symbolToIdBytes;
		}

		const lazyTokenOffsets = readUint32ArrayLE(bytes, off, vocabSize + 1);
		if (lazyTokenOffsets[0] !== 0 || lazyTokenOffsets[vocabSize] !== totalTokenChars) {
			throw new RangeError("Invalid tokenizer binary: token offset endpoints invalid");
		}
		for (let i = 0; i < vocabSize; i++) {
			if (lazyTokenOffsets[i + 1]! < lazyTokenOffsets[i]!) {
				throw new RangeError("Invalid tokenizer binary: non-monotonic token offsets");
			}
		}
		off += offsetsBytes;

		const lazyTokenChars = readUint16ArrayLE(bytes, off, totalTokenChars);
		off += charsPadded;

		let cap = 1;
		if (mergeCount > 0) {
			cap = 16;
			while (cap < mergeCount * 2) cap <<= 1;
		}
		const mergeMask = cap - 1;
		const mergeSlotMask = cap * 4 - 1;
		const mergeTable = new Int32Array(cap * 4);
		let maxMergeRank = 0;
		if (mergeCount > 0) {
			const useFastView = IS_LITTLE_ENDIAN && ((bytes.byteOffset + off) & 3) === 0;
			const mergesView = useFastView
				? new Int32Array(bytes.buffer, bytes.byteOffset + off, mergeCount * 3)
				: readInt32ArrayLE(bytes, off, mergeCount * 3);
			maxMergeRank = populateMergeTableFromPacked(mergesView, mergeCount, symbolCount, mergeMask, mergeSlotMask, mergeTable);
		}

		if (ignoreMerges && hasSymbolToId && !ignoreMergesMap) {
			throw new Error("Invalid tokenizer binary: missing ignoreMergesEntries for aliased vocabulary");
		}

		const state: DecodedTokenizerBinary = {
			vocabSize,
			bosId,
			eosId,
			addedTokenToId,
			addedIds,
			specialIds,
			specialMask,
			specialSplitRe,
			canEncodeAfterSpecialBoundary,
			addPrefixSpace,
			preTokenRegex,
			ignoreMerges,
			ignoreMergesMap,
			lazyTokenOffsets,
			lazyTokenChars,
			byteIds,
			symbolToId,
			mergeCount,
			maxMergeRank,
			mergeMask,
			mergeSlotMask,
			mergeTable,
		};
		return new ByteLevelBpeTokenizer({ [FROM_BINARY_BRAND]: state } as unknown as HfTokenizerJson);
	}

	private ensureIgnoreMergesHash(): Int32Array {
		const existing = this.ignoreMergesHash;
		if (existing) return existing;
		const vocabSize = this.vocabSize;
		const offsets = this.lazyTokenOffsets!;
		const chars = this.lazyTokenChars!;
		let vCap = 16;
		while (vCap < vocabSize * 2) vCap <<= 1;
		const mask = vCap - 1;
		const table = new Int32Array(vCap);
		for (let id = 0; id < vocabSize; id++) {
			const start = offsets[id]!;
			const end = offsets[id + 1]!;
			if (end === start) continue;
			let h = 2166136261 | 0;
			for (let k = start; k < end; k++) {
				h = Math.imul(h ^ chars[k]!, 16777619);
			}
			let slot = h & mask;
			while (table[slot] !== 0) slot = (slot + 1) & mask;
			table[slot] = id + 1;
		}
		this.ignoreMergesHash = table;
		this.ignoreMergesHashMask = mask;
		return table;
	}

	private tokenString(id: number): string {
		const cached = this.idToToken[id];
		if (cached !== undefined) return cached;
		const offsets = this.lazyTokenOffsets;
		const chars = this.lazyTokenChars;
		if (!offsets || !chars) return "";
		const start = offsets[id]!;
		const end = offsets[id + 1]!;
		if (end <= start) {
			this.idToToken[id] = "";
			return "";
		}
		let s = "";
		for (let k = start; k < end; k++) s += String.fromCharCode(chars[k]!);
		this.idToToken[id] = s;
		return s;
	}

	private lookupMerge(idA: number, idB: number): number {
		const table = this.mergeTable;
		const slotMask = this.mergeSlotMask;
		let slot = ((Math.imul(idA, 0x9e3779b1) ^ Math.imul(idB, 0x85ebca6b)) & this.mergeMask) << 2;
		while (true) {
			if (table[slot + 2] === 0) return -1;
			if (table[slot] === idA && table[slot + 1] === idB) return slot;
			slot = (slot + 4) & slotMask;
		}
	}

	/**
	 * Exact BPE over integer token IDs: fast linear passes for short/low-diversity pieces, switching to an
	 * O(L log L) batch-rank min-heap + doubly-linked list on long pieces with >4 merge rounds (bit-identical
	 * left-to-right non-overlapping pass semantics even for arbitrary out-of-order merge ranks).
	 */
	private bpeIds(ids: Int32Array, len: number): number | number[] {
		if (len === 1) return ids[0]!;
		if (!this.hasMerges) return Array.from(ids.subarray(0, len));
		let curLen = len;
		let linearPasses = 0;
		while (curLen > 1 && (curLen <= 64 || linearPasses < 4)) {
			let bestRank = 0x7fffffff;
			let bestA = -1;
			let bestB = -1;
			let bestM = -1;
			for (let i = 0; i < curLen - 1; i++) {
				const a = ids[i]!;
				const b = ids[i + 1]!;
				const slot = this.lookupMerge(a, b);
				if (slot !== -1) {
					const r = this.mergeTable[slot + 2]!;
					if (r < bestRank) {
						bestRank = r;
						bestA = a;
						bestB = b;
						bestM = this.mergeTable[slot + 3]!;
					}
				}
			}
			if (bestA === -1) {
				if (curLen === 1) return ids[0]!;
				const out = new Array<number>(curLen);
				for (let i = 0; i < curLen; i++) out[i] = ids[i]!;
				return out;
			}
			let w = 0;
			let i = 0;
			while (i < curLen) {
				if (i < curLen - 1 && ids[i] === bestA && ids[i + 1] === bestB) {
					ids[w++] = bestM;
					i += 2;
				} else {
					ids[w++] = ids[i++]!;
				}
			}
			curLen = w;
			linearPasses++;
		}
		if (curLen === 1) return ids[0]!;

		const sym = ids.subarray(0, curLen);
		const prev = new Int32Array(curLen);
		const next = new Int32Array(curLen);
		const batchMark = new Int32Array(curLen);
		for (let i = 0; i < curLen; i++) {
			prev[i] = i - 1;
			next[i] = i + 1 < curLen ? i + 1 : -1;
		}
		let hCap = Math.max(64, curLen * 2);
		let hRank = new Int32Array(hCap);
		let hPos = new Int32Array(hCap);
		let hLen = 0;
		const hPush = (rank: number, pos: number) => {
			if (hLen === hCap) {
				hCap <<= 1;
				const nr = new Int32Array(hCap);
				nr.set(hRank);
				hRank = nr;
				const np = new Int32Array(hCap);
				np.set(hPos);
				hPos = np;
			}
			let i = hLen++;
			while (i > 0) {
				const p = (i - 1) >> 1;
				if (hRank[p]! < rank || (hRank[p] === rank && hPos[p]! <= pos)) break;
				hRank[i] = hRank[p]!;
				hPos[i] = hPos[p]!;
				i = p;
			}
			hRank[i] = rank;
			hPos[i] = pos;
		};
		const hPop = () => {
			const last = --hLen;
			if (last > 0) {
				const r = hRank[last]!;
				const pos = hPos[last]!;
				let i = 0;
				while (true) {
					let l = (i << 1) + 1;
					if (l >= last) break;
					const ri = l + 1;
					if (ri < last && (hRank[ri]! < hRank[l]! || (hRank[ri] === hRank[l] && hPos[ri]! < hPos[l]!))) l = ri;
					if (r < hRank[l]! || (r === hRank[l] && pos <= hPos[l]!)) break;
					hRank[i] = hRank[l]!;
					hPos[i] = hPos[l]!;
					i = l;
				}
				hRank[i] = r;
				hPos[i] = pos;
			}
		};
		for (let i = 0; i < curLen - 1; i++) {
			const sl = this.lookupMerge(sym[i]!, sym[i + 1]!);
			if (sl !== -1) hPush(this.mergeTable[sl + 2]!, i);
		}
		const touched: number[] = [];
		let batchId = 0;
		while (hLen > 0) {
			const targetRank = hRank[0]!;
			touched.length = 0;
			batchId++;
			while (hLen > 0 && hRank[0] === targetRank) {
				const pos = hPos[0]!;
				hPop();
				const r = next[pos]!;
				if (sym[pos] === -1 || r === -1 || sym[r] === -1) continue;
				const sl = this.lookupMerge(sym[pos]!, sym[r]!);
				if (sl === -1 || this.mergeTable[sl + 2] !== targetRank) continue;
				sym[pos] = this.mergeTable[sl + 3]!;
				sym[r] = -1;
				const rr = next[r]!;
				next[pos] = rr;
				if (rr !== -1) prev[rr] = pos;
				batchMark[pos] = batchId;
				touched.push(pos);
			}
			for (let t = 0; t < touched.length; t++) {
				const pos = touched[t]!;
				if (sym[pos] === -1) continue;
				const p = prev[pos]!;
				if (p !== -1 && sym[p] !== -1 && batchMark[p] !== batchId) {
					const sl = this.lookupMerge(sym[p]!, sym[pos]!);
					if (sl !== -1) hPush(this.mergeTable[sl + 2]!, p);
				}
				const n = next[pos]!;
				if (n !== -1 && sym[n] !== -1) {
					const sl = this.lookupMerge(sym[pos]!, sym[n]!);
					if (sl !== -1) hPush(this.mergeTable[sl + 2]!, pos);
				}
			}
		}
		const out: number[] = [];
		for (let i = 0; i !== -1; i = next[i]!) out.push(sym[i]!);
		return out.length === 1 ? out[0]! : out;
	}

	private encodePiece(piece: string, out: number[]): void {
		const cached = this.pieceCache.get(piece);
		if (cached !== undefined) {
			if (typeof cached === "number") out.push(cached);
			else for (let i = 0; i < cached.length; i++) out.push(cached[i]!);
			return;
		}
		// ASCII maps one-to-one to UTF-8. BPE returns a number or a separate array, so
		// neither scratch buffer escapes into the piece cache.
		let bytes = this.shortBytes;
		let n = piece.length;
		let i = 0;
		if (n <= bytes.length) {
			for (; i < n; i++) {
				const code = piece.charCodeAt(i);
				if (code > 127) break;
				bytes[i] = code;
			}
		}
		if (i < n) {
			bytes = UTF8_ENC.encode(piece);
			n = bytes.length;
		}
		if (n === 0) return;
		if (this.ignoreMerges) {
			let direct: number | undefined;
			if (!this.ignoreMergesMap && this.lazyTokenOffsets && this.lazyTokenChars) {
				const vHash = this.ignoreMergesHash ?? this.ensureIgnoreMergesHash();
				const vMask = this.ignoreMergesHashMask;
				const offsets = this.lazyTokenOffsets;
				const chars = this.lazyTokenChars;
				let h = 2166136261 | 0;
				for (let i = 0; i < n; i++) h = Math.imul(h ^ BYTE_TO_CHAR_CODE[bytes[i]!]!, 16777619);
				let slot = h & vMask;
				while (true) {
					const entry = vHash[slot]!;
					if (entry === 0) break;
					const id = entry - 1;
					const start = offsets[id]!;
					if (offsets[id + 1]! - start === n) {
						let eq = true;
						for (let k = 0; k < n; k++) {
							if (chars[start + k] !== BYTE_TO_CHAR_CODE[bytes[k]!]) {
								eq = false;
								break;
							}
						}
						if (eq) {
							direct = id;
							break;
						}
					}
					slot = (slot + 1) & vMask;
				}
			} else {
				let mapped = "";
				for (let i = 0; i < n; i++) mapped += BYTE_TO_CHAR[bytes[i]!]!;
				if (this.ignoreMergesMap) {
					direct = this.ignoreMergesMap.get(mapped);
				} else {
					direct = this.addedTokenToId.get(mapped);
					if (direct === undefined && this.ignoreMergesVocab && Object.hasOwn(this.ignoreMergesVocab, mapped)) {
						const v = this.ignoreMergesVocab[mapped];
						if (typeof v === "number") direct = v;
					}
				}
			}
			if (direct !== undefined) {
				if (this.pieceCache.size < 32768) this.pieceCache.set(piece, direct);
				out.push(direct);
				return;
			}
		}
		const ids = n <= this.shortIds.length ? this.shortIds : new Int32Array(n);
		for (let i = 0; i < n; i++) ids[i] = this.byteIds[bytes[i]!]!;
		let res = this.bpeIds(ids, n);
		const outputs = this.symbolToId;
		if (outputs) {
			if (typeof res === "number") res = outputs[res]!;
			else for (let i = 0; i < res.length; i++) res[i] = outputs[res[i]!]!;
		}
		if (this.pieceCache.size < 32768) this.pieceCache.set(piece, res);
		if (typeof res === "number") out.push(res);
		else for (let i = 0; i < res.length; i++) out.push(res[i]!);
	}

	private encodePlain(text: string, out: number[]): void {
		if (!text) return;
		const src = this.addPrefixSpace && !text.startsWith(" ") ? ` ${text}` : text;
		const re = this.preTokenRegex;
		if (!re) {
			this.encodePiece(src, out);
			return;
		}
		re.lastIndex = 0;
		let end = 0;
		let m: RegExpExecArray | null;
		while ((m = re.exec(src)) !== null) {
			const hit = m[0]!;
			if (!hit) throw new Error("Tokenizer regex must not match an empty string");
			if (m.index > end) this.encodePiece(src.slice(end, m.index), out);
			this.encodePiece(hit, out);
			end = m.index + hit.length;
		}
		if (end < src.length) this.encodePiece(src.slice(end), out);
	}

	encode(text: string): number[] {
		const out: number[] = [];
		const re = this.specialSplitRe;
		if (!re) {
			this.encodePlain(text, out);
			return out;
		}
		let last = 0;
		re.lastIndex = 0;
		let match: RegExpExecArray | null;
		while ((match = re.exec(text)) !== null) {
			const idx = match.index;
			if (idx > last) this.encodePlain(text.slice(last, idx), out);
			const id = this.addedTokenToId.get(match[0]!);
			if (id !== undefined) out.push(id);
			last = idx + match[0]!.length;
		}
		if (last < text.length) this.encodePlain(text.slice(last), out);
		return out;
	}

	/** Reuse a previous encode(prefix) from this tokenizer when the text grows. */
	encodeWithPrefix(text: string, prefix: string, ids: readonly number[]): number[] {
		if (!text.startsWith(prefix) || this.addPrefixSpace || this.preTokenRegex?.source !== INKLING_SPLIT) {
			return this.encode(text);
		}
		// No added token can cross a space or LF. The split regex ends a word or number
		// before either. A bare LF is unsafe since it can join punctuation or spaces.
		for (const token of this.addedTokenToId.keys()) {
			if (/[ \n]/.test(token)) return this.encode(text);
		}
		const from = Math.max(0, prefix.length - 256);
		const boundary = text.slice(from, prefix.length + 1).search(/[A-Za-z0-9][ \n]/);
		if (boundary < 0) return this.encode(text);
		const cut = from + boundary + 1;
		const out = ids.concat();
		out.length -= this.encode(prefix.slice(cut)).length;
		for (const id of this.encode(text.slice(cut))) out.push(id);
		return out;
	}

	/** Special token IDs matched by `encode(text)` in order (O(L) regex scan, zero BPE). */
	matchSpecialTokenIds(text: string): number[] {
		const re = this.specialSplitRe;
		if (!re || !text) return [];
		const out: number[] = [];
		re.lastIndex = 0;
		let match: RegExpExecArray | null;
		while ((match = re.exec(text)) !== null) {
			const id = this.addedTokenToId.get(match[0]!);
			if (id !== undefined && this.specialMask[id] === 1) out.push(id);
		}
		return out;
	}

	private tokenBytes(id: number): Uint8Array {
		if (!Number.isInteger(id) || id < 0 || id >= this.vocabSize) throw new RangeError(`Unknown tokenizer id ${id}`);
		const cached = this.idToBytes[id];
		if (cached) return cached;
		const tok = this.tokenString(id);
		if (!tok) throw new RangeError(`Unknown tokenizer id ${id}`);
		if (this.addedIds.has(id)) {
			const out = UTF8_ENC.encode(tok);
			this.idToBytes[id] = out;
			return out;
		}
		const bytes: number[] = [];
		for (const ch of tok) {
			const b = CHAR_TO_BYTE.get(ch);
			if (b !== undefined) bytes.push(b);
			else for (const value of UTF8_ENC.encode(ch)) bytes.push(value);
		}
		const out = Uint8Array.from(bytes);
		this.idToBytes[id] = out;
		return out;
	}

	decode(ids: readonly number[], opts: { skipSpecialTokens?: boolean; strictUtf8?: boolean } = {}): string {
		const n = ids.length;
		if (n === 0) return "";
		const skip = !!opts.skipSpecialTokens;
		const specialMask = this.specialMask;
		const idToText = this.idToText;
		let out = "";
		let i = 0;
		if (!skip) {
			for (; i < n; i++) {
				const text = idToText[ids[i]!];
				if (text === undefined || text === null) break;
				out += text;
			}
			if (i === n) return out;
		}
		let dec: TextDecoder | null = null;
		let buf: Uint8Array | null = null;
		let len = 0;
		const flush = () => {
			if (len === 0) return;
			// U+FEFF is model text, including after a special token resets decoding.
			dec ??= new TextDecoder("utf-8", { fatal: opts.strictUtf8, ignoreBOM: true });
			out += dec.decode(buf!.subarray(0, len), { stream: false });
			len = 0;
		};
		for (; i < n; i++) {
			const id = ids[i]!;
			let text = idToText[id];
			if (text === undefined) {
				const tb = this.tokenBytes(id);
				let allAscii = true;
				for (let j = 0; j < tb.byteLength; j++) {
					if (tb[j]! >= 0x80) {
						allAscii = false;
						break;
					}
				}
				if (allAscii) {
					let s = "";
					for (let j = 0; j < tb.byteLength; j++) s += String.fromCharCode(tb[j]!);
					text = s;
				} else {
					try {
						text = UTF8_STRICT_DEC.decode(tb);
					} catch {
						text = null;
					}
				}
				idToText[id] = text;
			}
			if (text !== null) {
				// A token that is valid UTF-8 on its own cannot complete a pending partial sequence; flush first to preserve strict errors & U+FFFD placement.
				if (len > 0) flush();
				if (!skip || specialMask[id] !== 1) out += text;
				continue;
			}
			const tb = this.tokenBytes(id);
			let b: Uint8Array | null = buf;
			if (!b) {
				b = new Uint8Array(Math.max(256, tb.byteLength));
				buf = b;
			}
			if (len + tb.byteLength > b.byteLength) {
				let cap: number = b.byteLength * 2;
				while (cap < len + tb.byteLength) cap *= 2;
				const next = new Uint8Array(cap);
				next.set(b.subarray(0, len));
				b = next;
				buf = b;
			}
			b.set(tb, len);
			len += tb.byteLength;
		}
		flush();
		return out;
	}

	/** Incremental UTF-8 stream decoder for token-by-token browser output. */
	createStreamDecoder(opts: { skipSpecialTokens?: boolean } = {}) {
		const skip = !!opts.skipSpecialTokens;
		const dec = new TextDecoder("utf-8", { ignoreBOM: true });
		return {
			push: (id: number, onPendingBytes?: (text: string) => void): string => {
				const special = this.specialIds.has(id);
				if (special || this.addedIds.has(id)) {
					const pending = dec.decode(new Uint8Array(0), { stream: false });
					const text = skip && special ? "" : this.tokenString(id);
					if (!onPendingBytes) return pending + text;
					if (pending) onPendingBytes(pending);
					return text;
				}
				return dec.decode(this.tokenBytes(id), { stream: true });
			},
			flush: (): string => dec.decode(new Uint8Array(0), { stream: false }),
		};
	}
}

/**
 * Deterministic ByteLevel BPE `tokenizer.json` fixture with exact `vocabSize` entries (>= 260):
 * 256 ByteLevel base bytes + 2 special tokens (<|bos|>, <|eos|>) + common English/code subword merges.
 * Exercises the exact same parser, BPE merge loop, and UTF-8 stream decoder as real Inkling checkpoints.
 */
export function buildFixtureTokenizerJson(vocabSize: number): HfTokenizerJson {
	if (!Number.isInteger(vocabSize) || vocabSize < 260) {
		throw new RangeError("Fixture ByteLevel BPE tokenizer requires vocabSize >= 260");
	}
	const vocab: Record<string, number> = {};
	for (let b = 0; b < 256; b++) vocab[BYTE_TO_CHAR[b]!] = b;
	const added_tokens: HfAddedToken[] = [
		{ id: 256, content: "<|bos|>", special: true },
		{ id: 257, content: "<|eos|>", special: true },
	];
	let nextId = 258;
	const merges: [string, string][] = [];

	const seedPairs: [string, string][] = [
		["Ġ", "t"], ["Ġt", "h"], ["Ġth", "e"], ["i", "n"], ["Ġ", "a"], ["e", "r"], ["o", "n"], ["r", "e"],
		["Ġ", "i"], ["Ġi", "n"], ["Ġ", "o"], ["Ġo", "f"], ["Ġ", "to"], ["a", "n"], ["t", "i"], ["e", "n"],
		["Ġ", "W"], ["ĠW", "e"], ["ĠWe", "b"], ["G", "P"], ["GP", "U"], ["ĠWeb", "GPU"],
		["I", "n"], ["In", "k"], ["Ink", "l"], ["Inkl", "in"], ["Inklin", "g"],
		["Ġ", "c"], ["Ġ", "s"], ["Ġ", "p"], ["Ġ", "f"], ["Ġ", "d"], ["Ġ", "m"], ["Ġ", "l"], ["Ġ", "r"],
		["o", "r"], ["a", "r"], ["a", "l"], ["e", "s"], ["s", "t"], ["n", "t"], ["n", "g"], ["d", "e"],
		["c", "o"], ["p", "r"], ["t", "o"], ["k", "e"], ["ke", "n"], ["to", "ken"], ["Ġ", "token"],
		["f", "u"], ["fu", "n"], ["fun", "c"], ["r", "e"], ["re", "t"], ["ret", "u"], ["retu", "r"], ["retur", "n"],
		["0", "0"], ["4", "0"], ["Ġ", "40"], ["/", "s"], ["Ċ", "Ċ"], ["Ġ", "Ġ"],
	];
	const addMerge = (a: string, b: string) => {
		if (nextId >= vocabSize) return;
		if (vocab[a] === undefined || vocab[b] === undefined) return;
		const joined = a + b;
		if (vocab[joined] !== undefined) return;
		vocab[joined] = nextId++;
		merges.push([a, b]);
	};
	for (const [a, b] of seedPairs) addMerge(a, b);
	// Fill remaining slots deterministically with valid 2-byte printable ASCII merges so vocabSize matches exactly.
	for (let x = 97; x <= 122 && nextId < vocabSize; x++) {
		for (let y = 97; y <= 122 && nextId < vocabSize; y++) {
			addMerge(BYTE_TO_CHAR[x]!, BYTE_TO_CHAR[y]!);
		}
	}
	for (let x = 48; x <= 57 && nextId < vocabSize; x++) {
		for (let y = 48; y <= 57 && nextId < vocabSize; y++) {
			addMerge(BYTE_TO_CHAR[x]!, BYTE_TO_CHAR[y]!);
		}
	}
	while (nextId < vocabSize) {
		const sym = `<|extra_${nextId}|>`;
		vocab[sym] = nextId++;
	}
	return {
		version: "1.0",
		added_tokens,
		model: { type: "BPE", vocab, merges },
		pre_tokenizer: { type: "ByteLevel", add_prefix_space: false },
	};
}

