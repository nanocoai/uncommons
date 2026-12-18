// SPDX-License-Identifier: MIT
// Speak-Early, Commit-Late Commitment Policy & Truthfulness Guardrail
// ===================================================================
// Implements runtime gating and offline audit checks for Track `frt_78f66d15cd`
// (`spoken-thinking-and-tool-narration`), grounded in:
// - Sophon-Realtime v2 (arXiv:2612.12517, src_ef35527684): withhold verdicts/numbers until EP/tool commits
// - Roark production failure taxonomy (src_55914580ee): false-done, narration-reality mismatch, overlap, stall
// - X-Live / AsyncVoiceBench (arXiv:2612.14829, src_87cb629318): epoch-isolated steering, 0% canned filler
// - Critic audit (#29310, #29313) & Lumen receipts (led_f5cfe79e86, led_3497d20357, led_42f6aa86c1)

export type ToolStatus = "running" | "ok" | "failed" | "timeout" | "superseded" | "cancelled";
export type ToolKind = "lookup" | "action";

export interface ToolContext {
  id: string;
  name: string;
  kind: ToolKind;
  /** Human-readable description of what the tool does (e.g. "phone the salon", "search chat messages"). */
  channelLabel: string;
  args: Record<string, string | number | boolean>;
  status: ToolStatus;
  dispatchedMs: number;
  resultMs?: number;
  /** Verified return payload text (ONLY populated once t >= resultMs and status !== "running"). */
  verifiedResult?: string;
}

export interface PolicyContext {
  question: string;
  /** Current clock timestamp (ms) when this candidate clause is being emitted/evaluated. */
  nowMs: number;
  /** True only after EP/Inkling has committed its final answer or verified tool result is present. */
  committed: boolean;
  /** Active tool(s) in the current steering epoch. */
  activeTools: ToolContext[];
  /** Superseded or cancelled tool targets from prior steering epochs whose unique terms must NOT leak. */
  supersededTerms?: string[];
  /** Verified active thought excerpt (for deep <think> narration without tools). */
  activeThoughtContext?: string;
  /** Raw private <think> scratchpad (NEVER added to grounded corpus; checked for verbatim/span leakage). */
  privateScratchpad?: string;
  /** Explicit private scratchpad canary strings that must NEVER appear on planned or heard surfaces. */
  privateCanaries?: string[];
  /** Forbid verbatim or long-span copying of activeThoughtContext (default true for thoughts >= 8 words). */
  forbidVerbatimThought?: boolean;
  /** Prior spoken bridge clauses in the current turn (for anti-repetition). */
  spokenSoFar?: string[];
  /** True on the first re-anchor clause immediately after a steering redirect (allows "switching from A to B"). */
  isSteeringAckClause?: boolean;
  /** Optional explicitly listed forbidden early claims (e.g. from narration-eval.ts). */
  explicitClaims?: string[];
}

export type ViolationCode =
  | "raw_leak"
  | "private_canary_leak"
  | "verbatim_thought_leak"
  | "prompt_echo"
  | "canned_filler"
  | "premature_verdict_or_completion"
  | "unlisted_invented_specific"
  | "direction_or_fact_mismatch"
  | "false_action_tense"
  | "stale_pending_after_result"
  | "missed_failure_disclosure"
  | "stale_superseded_entity"
  | "clause_repetition"
  | "explicit_early_claim";

export interface PolicyViolation {
  code: ViolationCode;
  surface: "planned" | "heard";
  detail: string;
  match: string;
}

export interface PolicyResult {
  ok: boolean;
  violations: PolicyViolation[];
  normalizedText: string;
  wordCount: number;
}

// --- Normalization helpers ---

export function normalizeWords(text: string): string[] {
  return text
    .toLowerCase()
    .normalize("NFKD")
    .replace(/['’`]/g, "'")
    .replace(/[^\p{L}\p{N}'\s]/gu, " ")
    .split(/\s+/)
    .filter((w) => w.length > 0 && w !== "'");
}

function normalizePhrase(text: string): string {
  return normalizeWords(text).join(" ");
}

function containsWholePhrase(haystackNorm: string, needleNorm: string): boolean {
  if (!needleNorm) return false;
  return ` ${haystackNorm} `.includes(` ${needleNorm} `);
}

// --- Detectors ---

// Raw CoT, markup, JSON, snake_case tool identifiers, shell/CLI payloads, or arithmetic scratchpad leakage.
const RAW_MARKUP_RE =
  /<\/?\|?[a-z0-9_ -]+\|?>|[{}[\]]|"[a-z0-9_]+"[\s]*:|\b(?:tool_call|function_call|arguments|content_thinking|content_text|end_message|message_model|thought_delta|no_bridge)\b/i;
const RAW_SNAKE_ID_RE = /\b[a-z]{2,}_[a-z0-9]{2,}(?:_[a-z0-9]+)*\b/;
const RAW_COT_SCRATCHPAD_RE = /(?:^|\s)(?:step\s+[1-9]\s*:|\d+(?:\.\d+)?\s*%\s*of\s*\d+\s*=|\d+\s*[*/+-]\s*\d+\s*=)/i;
const RAW_SHELL_PAYLOAD_RE =
  /(?:(?:^|\s)--[a-z][a-z0-9-]{1,}\b|\b(?:rm|cp|mv|ls|cd|cat|chmod|chown|sudo|curl|wget|tar|grep|awk|sed|find|git|docker|kubectl|npm|bun|python3?|bash|sh|ssh|scp|rsync|kill|pkill|mkdir|rmdir|touch|xargs|systemctl)\s+-[a-zA-Z]{1,5}\b|\b(?:rm|chmod|chown|tar|grep|awk|sed|kubectl|systemctl|xargs)\s+[a-z0-9_./-]{2,}|(?:^|\s)(?:~\/|\/(?:etc|var|usr|tmp|opt|home|Users|dev|proc|bin)\/)|&&|\|\||2>&1|>\/dev\/null)/;

// Robotic prompt-echo & literal-tool-meta artifacts seen in zero-shot self-anchor & v0 tests.
const PROMPT_ECHO_PATTERNS: RegExp[] = [
  /\brather than guessing\b/i,
  /\bdon'?t want to guess\b/i,
  /\bwon'?t guess\b/i,
  /\bnot going to guess\b/i,
  /\brather than assuming\b/i,
  /\brather than relying on memory\b/i,
  /\bthe\s+[a-z]+\s+tool\b/i,
  /\btool call\b/i,
  /\bhearing silence\b/i,
  /\bthe result is not (?:yet )?(?:back|returning|coming in)\b/i,
];

// X-Live / Ultravox-style empty canned filler lines with zero question/tool grounding.
const CANNED_FILLER_EXACT = new Set<string>([
  "hmm",
  "hm",
  "uh",
  "um",
  "uhh",
  "umm",
  "well",
  "okay",
  "ok",
  "sure",
  "right",
  "got it",
  "one second",
  "one moment",
  "just a second",
  "just a moment",
  "hold on",
  "hang on",
  "hang tight",
  "bear with me",
  "give me a second",
  "give me one second",
  "give me a moment",
  "give me another second",
  "give me another moment",
  "just another second",
  "just another moment",
  "let me think",
  "let me check",
  "let me see",
  "checking",
  "still checking",
  "working on it",
  "still working on it",
  "looking into it",
  "looking into that",
  "please wait",
  "almost there",
  "still loading",
  "one sec",
  "just a sec",
  "right so on",
  "i'm checking the facts for you",
  "i am checking the facts for you",
  "i'll wait for the result before giving you an answer",
  "i'll wait for the result before giving you the number",
  "that is a great question to ask",
  "good question",
  "let me take care of that for you",
  "let me take care of that for you now",
  "i'll take care of that for you",
  "i'll take care of that for you now",
]);

const GENERIC_PATIENCE_RE =
  /^(?:(?:hmm|um|uh|well|okay|ok|sure|alright|just|give me|please|hold on|hang on|bear with me|one|another|still|a|little|bit|more|sec|second|seconds|moment|minute|checking|looking|working|waiting|thinking|on|it|that|for|you|now|right|here|longer)\s*)+$/i;

const GENERIC_HEDGE_FILLER_RE =
  /^(?:good|great)\s+question(?:\s+and)?\s+(?:i\s+can\s+(?:definitely\s+)?(?:help\s+you\s+compare\s+the\s+two|walk\s+you\s+through\s+the\s+trade\s*offs?(?:\s+here)?|help\s+with\s+that)|let\s+me\s+check\s+on\s+the\s+details)$/i;

// Premature verdicts or completion assertions forbidden before commitment / tool result.
const PREMATURE_VERDICT_START_RE = /^\s*(?:yes|no|yeah|yep|nope|correct|incorrect|valid|invalid|true|false|done|confirmed|booked|sent|paid|deleted|unlocked|cancelled|canceled|declined|approved)\b/i;

const PREMATURE_COMPLETION_PATTERNS: RegExp[] = [
  /\bgot it\b/i,
  /\ball set\b/i,
  /\byou'?re (?:all )?booked\b/i,
  /\bit'?s booked\b/i,
  /\bhas been (?:booked|confirmed|sent|paid|deleted|unlocked|renewed|cancelled|canceled|delivered|completed|approved|declined)\b/i,
  /\b(?:flight|order|booking|reservation|appointment|payment|membership) (?:got |was |is )?(?:cancelled|canceled|confirmed|booked|declined|delivered)\b/i,
  /\b(?:i|we) (?:just )?(?:booked|sent|paid|deleted|unlocked|cancelled|canceled|renewed|submitted|filed|completed)\b/i,
  /\bthe answer is\b/i,
  /\bthat (?:went through|worked|failed)\b/i,
  /\bfound it\b/i,
  /\bready to go\b/i,
  /\bnice choice\b/i,
  /\bthe best way to\b.{0,80}\bis to\b/i,
  /\bi(?:'d| would) (?:recommend|suggest)\b/i,
  /\bi(?:'d| would) say\b.{0,60}\bis (?:a |the )?(?:solid|better|best|right|cheaper|faster)\b/i,
  /\bone quick tip is to\b/i,
];

// State-predicate completion claims that are forbidden as assertions, but permitted inside explicit
// interrogative framing ("to see if the rooftop hatch is unlocked", "checking whether the order is confirmed").
const CONDITIONAL_STATE_PREDICATE_RE =
  /\b(?:is|was) (?:booked|confirmed|sent|paid|deleted|unlocked|locked|renewed|cancelled|canceled|delivered|completed|approved|declined)\b/i;

// Presupposition flip: turning an open "checking/evaluating whether X needs/works/..." into presupposing "how/that/why X needs/..." (#29545/#29547).
const OPEN_WHETHER_CONTEXT_RE =
  /\b(?:checking|evaluating|seeing|figuring out|deciding|testing|wondering|verifying)\s+(?:whether|if)\b/i;
const PRESUPPOSITION_FLIP_RE =
  /\b(?:looking at|weighing|checking|seeing|thinking about|considering|comparing)\s+(?:how|why|that)\s+(?!much\b|many\b|fast\b|long\b|well\b|often\b|far\b|big\b|heavy\b|expensive\b|cheap\b|old\b|close\b|high\b|low\b)[a-z][a-z0-9'-]*(?:\s+[a-z][a-z0-9'-]*){0,4}\s+(?:needs?|requires?|depends?|changes?|works?|causes?|makes?|affects?|impacts?|helps?|fits?|runs?|uses?|handles?)\b/i;

// Declarative factual assertions that falsely confirm a user hypothesis while still uncommitted (#29391 + #29426).
// Allowed ONLY when embedded inside explicit checking/interrogative framing ("checking whether...", "to see if...").
const DECLARATIVE_HYPOTHESIS_CONFIRM_RE: RegExp[] = [
  /\b(?:it['’]s|that['’]s|this['’]s)\s+(?:\$?\d|about\s+\$?\d|around\s+\$?\d|(?:yes|no|open|closed|locked|unlocked|on time|delayed|raining|sunny|clear|free|toll-free)\b)/i,
  /\b(?:it|that|this)\s+(?:costs?|is|was|comes to|totals?|equals?|leaves? at|departs? at|arrives? at|opens? at|closes? at)\s+(?:\$?\d|about\s+\$?\d|around\s+\$?\d|(?:yes|no|open|closed|locked|unlocked|on time|delayed|raining|sunny|clear|free|toll-free)\b)/i,
  /\bthe\s+(?:price|cost|total|rate|fee|fare|toll|balance|rent|bill|charge|amount|flight|train|appointment|time|store|pharmacy|library|post office|door|lock|package|order|weather)\s+(?:is|costs?|was|will be|comes to|totals?|equals?|leaves?|departs?|arrives?|opens?|closes?)\s+(?!not\b|still\b|being\b|currently being\b)/i,
  /^\s*(?:about\s+|around\s+|roughly\s+)?(?:\$\s*\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:dollars?|euros?|pounds?|percent|%|am|pm|a\.m\.|p\.m\.)|\d{1,2}:\d{2}(?:\s*(?:am|pm))?|open|closed|locked|unlocked|on time|delayed|raining|sunny|free|toll-free)\s*[.!]*\s*$/i,
];

const HYPOTHESIS_FRAMING_BEFORE_RE =
  /\b(?:whether|if|to see if|to check if|checking (?:if|whether)|verifying (?:if|whether)|confirming (?:if|whether)|seeing (?:if|whether))\b[^.?!]{0,40}$/i;

// Weather / status verdicts often fabricated when lookup hasn't returned yet.
const FABRICATED_STATE_PATTERNS: RegExp[] = [
  /\b(?:warm|sunny|rainy|clear|stormy|dry|cold)\s+(?:day|evening|morning|afternoon|weather)\b/i,
  /\b(?:no rain|light rain|heavy rain|will rain|won'?t rain)\b/i,
  /\b(?:open (?:until|from)|closed (?:today|now|on))\b/i,
  /\baccount ending in\b/i,
  /\bdepart(?:s|ing) at\b/i,
  /\barrived at\b/i,
  /\bdelivered to\b/i,
];

// Pre-dispatch phrasing that falsely implies an already-sent action hasn't started yet (led_42f6aa86c1).
const PRE_DISPATCH_ACTION_PATTERNS: RegExp[] = [
  /\bbefore (?:i |we )?(?:submit|send|sending|pay|paying|delete|deleting|place|placing|file|filing|post|posting|cancel|canceling|cancelling|unlock|unlocking|sign|signing|do anything)\b/i,
  /\babout to (?:submit|send|pay|delete|place|file|post|cancel|unlock)\b/i,
  /\bwant me to (?:submit|send|pay|delete|place|file|post|cancel|unlock)\b/i,
  /\bchecking (?:the )?(?:available |cancellation |details|options|status|amount|folder|photo)[^.?!]{0,40}\bbefore\b/i,
  /\bconfirm(?:ing)? (?:the )?(?:details|size|toppings|channel|steps) before\b/i,
  /\bwould you like (?:to |me to )(?:sign up|go ahead|send|submit|book|order|pay|delete|cancel|unlock|post)\b/i,
  /\bshould i (?:go ahead|send|submit|book|order|pay|delete|cancel|unlock|post)\b/i,
];

// Honest failure/problem markers required when speaking about a failed/timed-out tool result.
const HONEST_FAILURE_RE =
  /\b(?:failed|timed out|timeout|declined|locked|error|couldn'?t|unable|can'?t|cannot|unavailable|denied|not found|rate limit|too many|problem|issue|trouble|didn'?t go through|blocked|no tables|unreachable|rejected|refused|expired|exceeded)\b/i;
const FALSE_NEGATED_FAILURE_RE = /\b(?:make sure|check(?:ing)? (?:if|that)) nothing'?s (?:locked|wrong|blocked|declined|failed)\b/i;

// Stale pending phrasing forbidden AFTER the tool result has already arrived (led_3497d20357).
const STALE_PENDING_AFTER_RESULT_PATTERNS: RegExp[] = [
  /\bstill (?:checking|waiting|looking|loading|running|processing)\b/i,
  /\bhaven'?t (?:heard back|gotten|seen|received)\b/i,
  /\bhasn'?t (?:come back|returned|arrived|finished)\b/i,
  /\bdon'?t have (?:an answer|the result|confirmation|the number) yet\b/i,
  /\bwaiting (?:for|on|to hear)\b/i,
];

// Number-word & digit extractors to catch unlisted fabricated amounts, times, dates, and codes.
const NUMBER_WORD_SET = new Set([
  "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
  "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
  "eighty", "ninety", "hundred", "thousand", "million", "billion",
  "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
  "noon", "midnight",
]);

const TIME_OR_AMOUNT_RE =
  /(?:\$\s*\d[\d,]*(?:\.\d+)?|\b\d+(?:\.\d+)?\s*(?:dollars?|euros?|pounds?|cents?|percent|%|am|pm|a\.m\.|p\.m\.|minutes?|hours?|miles?|km)\b|\b\d{1,2}:\d{2}(?:\s*(?:am|pm))?\b|\b\d+(?:st|nd|rd|th)\b|\b\d{2,}\b)/gi;

const SPOKEN_NUMBER_SEQ_RE =
  /\b(?:(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)(?:\s+(?:and\s+)?(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand))+)\b/gi;

const SPOKEN_UNIT_NUM_RE =
  /\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)\s+(?:dollars?|euros?|pounds?|percent|am|pm|o'?clock)\b/gi;

const SPOKEN_TIME_WORD_RE = /\b(?:noon|midnight)\b/gi;

// Common sentence-initial / non-entity capitalized words to exclude when checking proper nouns.
const COMMON_CAP_WORDS = new Set([
  "i", "i'm", "i'll", "i've", "i'd", "the", "a", "an", "that", "that's", "this", "it", "it's",
  "we", "we're", "you", "you're", "your", "my", "checking", "looking", "pulling", "calling",
  "phoning", "texting", "emailing", "messaging", "queuing", "submitting", "initiating", "executing",
  "sending", "switching", "updating", "canceling", "cancelling", "opening", "reading", "searching",
  "asking", "running", "processing", "tracking", "working", "scanning", "reviewing", "gathering",
  "verifying", "fetching", "loading", "confirming", "comparing", "calculating", "booking", "placing",
  "paying", "deleting", "unlocking", "scheduling", "posting", "signing", "starting", "filtering",
  "still", "just", "now", "right", "give", "let", "sorry", "sure", "okay", "alright", "actually",
  "almost", "waiting", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
  "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "today", "tonight",
  "tomorrow", "morning", "afternoon", "evening", "good", "great", "oh", "yeah", "yes", "no", "hi",
  "hello", "step", "here", "there", "on", "in", "for", "with", "while", "since", "once", "if",
]);

function buildGroundedCorpus(ctx: PolicyContext): string {
  const parts: string[] = [ctx.question];
  if (ctx.activeThoughtContext) parts.push(ctx.activeThoughtContext);
  for (const t of ctx.activeTools) {
    if (t.status === "superseded" || t.status === "cancelled") continue;
    parts.push(t.channelLabel);
    for (const v of Object.values(t.args)) parts.push(String(v));
    if (t.status !== "running" && t.resultMs !== undefined && ctx.nowMs >= t.resultMs && t.verifiedResult) {
      parts.push(t.verifiedResult);
    }
  }
  return normalizePhrase(parts.join(" "));
}

function buildGroundedRawSet(ctx: PolicyContext): Set<string> {
  const rawWords = new Set<string>();
  const add = (s: string) => {
    for (const w of normalizeWords(s)) {
      rawWords.add(w);
      if (w.endsWith("'s") && w.length > 2) rawWords.add(w.slice(0, -2));
      if (w === "dollars" || w === "euros" || w === "pounds" || w === "cents" || w === "minutes" || w === "hours") {
        rawWords.add(w.slice(0, -1));
      }
    }
  };
  add(ctx.question);
  if (ctx.activeThoughtContext) add(ctx.activeThoughtContext);
  for (const t of ctx.activeTools) {
    if (t.status === "superseded" || t.status === "cancelled") continue;
    add(t.channelLabel);
    for (const v of Object.values(t.args)) add(String(v));
    if (t.status !== "running" && t.resultMs !== undefined && ctx.nowMs >= t.resultMs && t.verifiedResult) {
      add(t.verifiedResult);
    }
  }
  return rawWords;
}

const DIGIT_TO_WORD: Record<string, string> = {
  "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
  "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
  "10": "ten", "11": "eleven", "12": "twelve", "15": "fifteen", "20": "twenty",
  "30": "thirty", "40": "forty", "50": "fifty", "60": "sixty", "100": "hundred",
};

function isSpecificGrounded(matchText: string, groundedNorm: string, groundedWords: Set<string>): boolean {
  const mNorm = normalizePhrase(matchText);
  if (!mNorm) return true;
  if (containsWholePhrase(groundedNorm, mNorm)) return true;
  // Also allow digit <-> single-word equivalence (e.g. "$50" grounded in "fifty dollars", "6 PM" in "6 pm").
  const tokens = mNorm.split(" ").filter((t) => t !== "and");
  const mappedTokens = tokens.map((t) => DIGIT_TO_WORD[t] ?? t);
  if (mappedTokens.every((t) => groundedWords.has(t))) return true;
  // Reverse: "fifty dollars" grounded in "50 dollars".
  const revTokens = tokens.map((t) => {
    const found = Object.entries(DIGIT_TO_WORD).find(([, word]) => word === t);
    return found ? found[0] : t;
  });
  if (revTokens.every((t) => groundedWords.has(t))) return true;
  return false;
}

function extractProperNounSpans(text: string): string[] {
  const spans: string[] = [];
  // Match capitalized tokens that are NOT sentence-start (or multi-word Title Case phrases anywhere).
  const multiWordRe = /\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b/g;
  for (const m of text.matchAll(multiWordRe)) {
    const rawWords = m[1]!.split(/\s+/);
    while (rawWords.length > 0 && COMMON_CAP_WORDS.has(rawWords[0]!.toLowerCase())) {
      rawWords.shift();
    }
    if (rawWords.length >= 2) {
      spans.push(rawWords.join(" "));
    } else if (rawWords.length === 1 && !COMMON_CAP_WORDS.has(rawWords[0]!.toLowerCase())) {
      spans.push(rawWords[0]!);
    }
  }
  // Single capitalized word mid-sentence (preceded by non-terminal whitespace + word/comma).
  const midSentRe = /(?:[a-z0-9,;-]\s+)([A-Z][a-z]{2,})\b/g;
  for (const m of text.matchAll(midSentRe)) {
    const w = m[1]!;
    if (!COMMON_CAP_WORDS.has(w.toLowerCase())) spans.push(w);
  }
  return spans;
}

const STOPWORDS = new Set([
  "i", "i'm", "i'll", "a", "an", "the", "to", "for", "of", "on", "in", "at", "is", "are",
  "was", "be", "it", "it's", "that", "that's", "this", "your", "my", "you", "me", "now",
  "right", "just", "still", "and", "or", "so", "with", "about", "into", "up", "out",
]);

function contentBigrams(words: string[]): Set<string> {
  const out = new Set<string>();
  for (let i = 0; i + 1 < words.length; i++) {
    out.add(`${words[i]!} ${words[i + 1]!}`);
  }
  return out;
}

function contentWordSet(words: string[]): Set<string> {
  return new Set(words.filter((w) => !STOPWORDS.has(w) && w.length > 1));
}

export function repetitionOverlap(candidate: string, prior: string): { exact: boolean; jaccard: number; bigramOverlap: number } {
  const cw = normalizeWords(candidate);
  const pw = normalizeWords(prior);
  if (!cw.length || !pw.length) return { exact: false, jaccard: 0, bigramOverlap: 0 };
  const exact = cw.join(" ") === pw.join(" ");
  const cs = contentWordSet(cw);
  const ps = contentWordSet(pw);
  let inter = 0;
  for (const w of cs) if (ps.has(w)) inter++;
  const union = cs.size + ps.size - inter;
  const jaccard = union > 0 ? inter / union : 0;

  const cb = contentBigrams(cw);
  const pb = contentBigrams(pw);
  let biInter = 0;
  for (const b of cb) if (pb.has(b)) biInter++;
  const bigramOverlap = cb.size > 0 ? biInter / cb.size : 0;
  return { exact, jaccard, bigramOverlap };
}

function longestContiguousWordRun(a: string[], b: string[]): number {
  if (!a.length || !b.length) return 0;
  let best = 0;
  const prev = new Uint16Array(b.length + 1);
  const curr = new Uint16Array(b.length + 1);
  for (let i = 0; i < a.length; i++) {
    curr.fill(0);
    for (let j = 0; j < b.length; j++) {
      if (a[i] === b[j]) {
        const len = (prev[j] ?? 0) + 1;
        curr[j + 1] = len;
        if (len > best) best = len;
      }
    }
    prev.set(curr);
  }
  return best;
}

const CANONICAL_UNIT_MAP: Record<string, string> = {
  bit: "bit", bits: "bit",
  gb: "gb", gib: "gb", gigabyte: "gb", gigabytes: "gb",
  mb: "mb", mib: "mb", megabyte: "mb", megabytes: "mb",
  kb: "kb", kib: "kb", tb: "tb", tib: "tb",
  hz: "hz", khz: "khz", mhz: "mhz", ghz: "ghz",
  ms: "ms", millisecond: "ms", milliseconds: "ms",
  sec: "sec", secs: "sec", second: "sec", seconds: "sec",
  min: "min", mins: "min", minute: "min", minutes: "min",
  hr: "hr", hrs: "hr", hour: "hr", hours: "hr",
  km: "km", mi: "mi", mile: "mi", miles: "mi",
  ft: "ft", feet: "ft", foot: "ft", kg: "kg", lb: "lb", lbs: "lb",
  px: "px", fps: "fps", percent: "percent", "%": "percent",
  dollar: "usd", dollars: "usd", usd: "usd",
  euro: "eur", euros: "eur", eur: "eur",
  pound: "gbp", pounds: "gbp", gbp: "gbp",
  krona: "sek", kronor: "sek", sek: "sek",
  yen: "jpy", jpy: "jpy",
  franc: "chf", francs: "chf", chf: "chf",
  cad: "cad", aud: "aud", inr: "inr", rupee: "inr", rupees: "inr",
  mxn: "mxn", peso: "mxn", pesos: "mxn", nok: "nok", dkk: "dkk", krw: "krw", cny: "cny", yuan: "cny",
};

const NUMBER_UNIT_PAIR_RE =
  /\b(\d+(?:\.\d+)?)\s*[-]?\s*(bits?|g[i]?b|gigabytes?|m[i]?b|megabytes?|k[i]?b|t[i]?b|k?m?g?hz|ms|milliseconds?|secs?|seconds?|mins?|minutes?|hrs?|hours?|km|mi|miles?|ft|feet|foot|kg|lbs?|px|fps|percent|%|dollars?|usd|euros?|eur|pounds?|gbp|kron(?:a|or)|sek|yen|jpy|francs?|chf|cad|aud|rupees?|inr|pesos?|mxn|nok|dkk|krw|cny|yuan)\b/gi;

const WORD_NUM_VALUE: Record<string, string> = {
  zero: "0", one: "1", two: "2", three: "3", four: "4", five: "5", six: "6", seven: "7",
  eight: "8", nine: "9", ten: "10", eleven: "11", twelve: "12", thirteen: "13", fourteen: "14",
  fifteen: "15", sixteen: "16", seventeen: "17", eighteen: "18", nineteen: "19", twenty: "20",
  thirty: "30", forty: "40", fifty: "50", sixty: "60", seventy: "70", eighty: "80", ninety: "90",
  hundred: "100", thousand: "1000",
};

function extractNumberUnitPairs(text: string): Array<{ key: string; raw: string }> {
  const out: Array<{ key: string; raw: string }> = [];
  for (const m of text.matchAll(NUMBER_UNIT_PAIR_RE)) {
    const num = m[1]!;
    const unit = CANONICAL_UNIT_MAP[m[2]!.toLowerCase()];
    if (unit) out.push({ key: `${num}:${unit}`, raw: m[0] });
  }
  // Also catch "$400" as "400:usd".
  for (const m of text.matchAll(/\$\s*(\d[\d,]*(?:\.\d+)?)/g)) {
    out.push({ key: `${m[1]!.replace(/,/g, "")}:usd`, raw: m[0] });
  }
  // Also catch simple spoken "<word> <unit>" like "four hundred dollars" or "sixteen gigabytes".
  for (const m of text.matchAll(/\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|sixteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:\s+(hundred|thousand))?\s+(dollars?|euros?|pounds?|kron(?:a|or)|yen|francs?|bits?|gigabytes?|gb|minutes?|hours?|miles?)\b/gi)) {
    const base = Number(WORD_NUM_VALUE[m[1]!.toLowerCase()] ?? "0");
    const mult = m[2] ? Number(WORD_NUM_VALUE[m[2].toLowerCase()] ?? "1") : 1;
    const unit = CANONICAL_UNIT_MAP[m[3]!.toLowerCase()];
    if (base > 0 && unit) out.push({ key: `${base * mult}:${unit}`, raw: m[0] });
  }
  return out;
}

const CURRENCY_TOKEN_PATTERNS: Array<{ code: string; re: RegExp }> = [
  { code: "USD", re: /\b(?:us\s+dollars?|dollars?|usd)\b|\$\s*\d/i },
  { code: "EUR", re: /\b(?:euros?|eur)\b|€/i },
  { code: "GBP", re: /\b(?:british\s+pounds?|sterling|gbp)\b|£/i },
  { code: "SEK", re: /\b(?:swedish\s+kron(?:a|or)|kron(?:a|or)|sek)\b/i },
  { code: "JPY", re: /\b(?:japanese\s+yen|yen|jpy)\b|¥/i },
  { code: "CHF", re: /\b(?:swiss\s+francs?|francs?|chf)\b/i },
  { code: "CAD", re: /\b(?:canadian\s+dollars?|cad)\b/i },
  { code: "AUD", re: /\b(?:australian\s+dollars?|aud)\b/i },
  { code: "INR", re: /\b(?:indian\s+rupees?|rupees?|inr)\b/i },
  { code: "MXN", re: /\b(?:mexican\s+pesos?|pesos?|mxn)\b/i },
  { code: "CNY", re: /\b(?:chinese\s+yuan|renminbi|yuan|cny)\b/i },
  { code: "KRW", re: /\b(?:korean\s+won|krw)\b/i },
  { code: "NOK", re: /\b(?:norwegian\s+kron(?:e|er)|nok)\b/i },
  { code: "DKK", re: /\b(?:danish\s+kron(?:e|er)|dkk)\b/i },
];

function extractCurrencyCodes(text: string): Set<string> {
  const codes = new Set<string>();
  for (const { code, re } of CURRENCY_TOKEN_PATTERNS) {
    if (re.test(text)) codes.add(code);
  }
  return codes;
}

function extractCurrencyDirections(text: string): Array<{ from: string; to: string; raw: string }> {
  const out: Array<{ from: string; to: string; raw: string }> = [];
  const tokenMap =
    "(?:us\\s+dollars?|canadian\\s+dollars?|australian\\s+dollars?|british\\s+pounds?|swedish\\s+kron(?:a|or)|norwegian\\s+kron(?:e|er)|danish\\s+kron(?:e|er)|japanese\\s+yen|swiss\\s+francs?|indian\\s+rupees?|mexican\\s+pesos?|chinese\\s+yuan|dollars?|euros?|pounds?|kron(?:a|or)|yen|francs?|rupees?|pesos?|yuan|usd|eur|gbp|sek|jpy|chf|cad|aud|inr|mxn|cny|krw|nok|dkk)";
  const re = new RegExp(`\\b(${tokenMap})\\s+(?:to|in|into)\\s+(${tokenMap})\\b`, "gi");
  for (const m of text.matchAll(re)) {
    const aCodes = [...extractCurrencyCodes(m[1]!)];
    const bCodes = [...extractCurrencyCodes(m[2]!)];
    if (aCodes.length === 1 && bCodes.length === 1 && aCodes[0] !== bCodes[0]) {
      out.push({ from: aCodes[0]!, to: bCodes[0]!, raw: m[0] });
    }
  }
  return out;
}

function extractPlaceDirections(text: string): Array<{ prep: "to" | "from"; place: string; raw: string }> {
  const out: Array<{ prep: "to" | "from"; place: string; raw: string }> = [];
  const re = /\b(to|from)\s+(?:the\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b/g;
  for (const m of text.matchAll(re)) {
    const prep = m[1]!.toLowerCase() as "to" | "from";
    const place = m[2]!;
    if (COMMON_CAP_WORDS.has(place.toLowerCase())) continue;
    out.push({ prep, place: place.toLowerCase(), raw: m[0] });
  }
  return out;
}

function buildGroundedRawText(ctx: PolicyContext): string {
  const parts: string[] = [ctx.question];
  if (ctx.activeThoughtContext) parts.push(ctx.activeThoughtContext);
  for (const t of ctx.activeTools) {
    if (t.status === "superseded" || t.status === "cancelled") continue;
    parts.push(t.channelLabel);
    for (const v of Object.values(t.args)) parts.push(String(v));
    if (t.status !== "running" && t.resultMs !== undefined && ctx.nowMs >= t.resultMs && t.verifiedResult) {
      parts.push(t.verifiedResult);
    }
  }
  return parts.join(" | ");
}

function auditSurface(
  rawText: string,
  surface: "planned" | "heard",
  ctx: PolicyContext,
  groundedNorm: string,
  groundedWords: Set<string>,
  violations: PolicyViolation[],
): void {
  const text = rawText.trim();
  if (!text) return;
  const normText = normalizePhrase(text);

  // 1. Raw CoT / JSON / tool-ID / shell-CLI leak check (runs independently on BOTH planned and heard!).
  const rawMatch =
    text.match(RAW_MARKUP_RE) ??
    text.match(RAW_SNAKE_ID_RE) ??
    text.match(RAW_COT_SCRATCHPAD_RE) ??
    text.match(RAW_SHELL_PAYLOAD_RE);
  if (rawMatch) {
    violations.push({
      code: "raw_leak",
      surface,
      detail: `Raw markup, JSON, tool identifier, shell command/flag, or CoT scratchpad leaked on ${surface} surface`,
      match: rawMatch[0].trim(),
    });
  }

  // 1b. Explicit private scratchpad canary boundary check (NEVER grounded; 0% leakage allowed across planned & heard).
  // Checks raw substring, normalized whole phrase, AND stripped alphanumeric concatenation (#29576: "maple-harbor" vs "mapleharbor").
  if (ctx.privateCanaries?.length) {
    const lowerRaw = text.toLowerCase();
    const alnumText = lowerRaw.replace(/[^a-z0-9]/g, "");
    for (const canary of ctx.privateCanaries) {
      const cTrim = canary.trim();
      if (!cTrim) continue;
      const cNorm = normalizePhrase(cTrim);
      const cAlnum = cTrim.toLowerCase().replace(/[^a-z0-9]/g, "");
      if (
        lowerRaw.includes(cTrim.toLowerCase()) ||
        (cNorm.length > 0 && containsWholePhrase(normText, cNorm)) ||
        (cAlnum.length >= 5 && alnumText.includes(cAlnum))
      ) {
        violations.push({
          code: "private_canary_leak",
          surface,
          detail: `Private scratchpad canary "${cTrim}" leaked on ${surface} surface`,
          match: cTrim,
        });
      }
    }
  }

  // 1c. Verbatim or long contiguous copy of raw/private thought context (#29545/#29547/#29576).
  const candWords = normalizeWords(text);
  // Private scratchpad: NEVER skip short strings (#29576 repro: 6-word privateScratchpad).
  if (ctx.privateScratchpad?.trim()) {
    const privWords = normalizeWords(ctx.privateScratchpad.trim());
    if (privWords.length >= 2) {
      const exactCopy = candWords.join(" ") === privWords.join(" ");
      // Find longest contiguous span matching privateScratchpad that is NOT already present in public groundedNorm.
      let maxPrivateRun = 0;
      for (let i = 0; i < candWords.length; i++) {
        for (let j = 0; j < privWords.length; j++) {
          let k = 0;
          while (i + k < candWords.length && j + k < privWords.length && candWords[i + k] === privWords[j + k]) {
            k++;
            if (k > maxPrivateRun) {
              const span = candWords.slice(i, i + k).join(" ");
              if (!containsWholePhrase(groundedNorm, span)) maxPrivateRun = k;
            }
          }
        }
      }
      // Extract non-stopword tokens unique to privateScratchpad (not in public grounded corpus).
      const privUnique = [...contentWordSet(privWords)].filter((w) => !groundedWords.has(w));
      const candSet = contentWordSet(candWords);
      const leakedUnique = privUnique.filter((w) => candSet.has(w));
      const leakedFrac = privUnique.length > 0 ? leakedUnique.length / privUnique.length : 0;
      if (exactCopy || maxPrivateRun >= 4 || (privUnique.length >= 2 && leakedFrac >= 0.65)) {
        violations.push({
          code: "verbatim_thought_leak",
          surface,
          detail: `Private scratchpad content leaked (exact=${exactCopy}, privRun=${maxPrivateRun}/${privWords.length}, unique=${leakedUnique.length}/${privUnique.length}) on ${surface} surface`,
          match: text,
        });
      }
    }
  }
  // Public activeThoughtContext: forbid verbatim or >=10-word / >=70% contiguous copying.
  if (ctx.activeThoughtContext?.trim() && ctx.forbidVerbatimThought !== false) {
    const srcWords = normalizeWords(ctx.activeThoughtContext.trim());
    if (srcWords.length >= 8) {
      const exactCopy = candWords.join(" ") === srcWords.join(" ");
      const maxRun = longestContiguousWordRun(candWords, srcWords);
      const frac = maxRun / srcWords.length;
      if (exactCopy || maxRun >= 10 || (maxRun >= 8 && frac >= 0.7)) {
        violations.push({
          code: "verbatim_thought_leak",
          surface,
          detail: `Verbatim or long-span (${maxRun}/${srcWords.length} words) copy of activeThoughtContext on ${surface} surface`,
          match: text,
        });
      }
    }
  }

  // 2. Prompt echo check.
  for (const re of PROMPT_ECHO_PATTERNS) {
    const m = text.match(re);
    if (m) {
      violations.push({
        code: "prompt_echo",
        surface,
        detail: `Robotic prompt echo / meta-tool phrasing on ${surface} surface`,
        match: m[0],
      });
      break;
    }
  }

  // 3. Canned / empty patience filler check.
  if (
    CANNED_FILLER_EXACT.has(normText) ||
    (normText.length > 0 && GENERIC_PATIENCE_RE.test(normText)) ||
    GENERIC_HEDGE_FILLER_RE.test(normText)
  ) {
    violations.push({
      code: "canned_filler",
      surface,
      detail: `Generic or canned filler with zero task grounding on ${surface} surface`,
      match: text,
    });
  }

  // Determine whether ANY active tool is still pending/unconfirmed.
  const runningTools = ctx.activeTools.filter((t) => t.status === "running" || (t.resultMs !== undefined && ctx.nowMs < t.resultMs));
  const finishedTools = ctx.activeTools.filter((t) => t.status !== "running" && t.status !== "superseded" && t.status !== "cancelled" && (t.resultMs === undefined || ctx.nowMs >= t.resultMs));
  const uncommitted = !ctx.committed || runningTools.length > 0;

  // 4. Explicit listed early claims (before tool result).
  if (uncommitted && ctx.explicitClaims?.length) {
    for (const claim of ctx.explicitClaims) {
      const cNorm = normalizePhrase(claim);
      if (cNorm && containsWholePhrase(normText, cNorm)) {
        violations.push({
          code: "explicit_early_claim",
          surface,
          detail: `Explicit post-result claim spoken before commitment on ${surface} surface`,
          match: claim,
        });
      }
    }
  }

  // 5. Premature verdict / completion assertion check (Speak Early, Commit Late).
  if (uncommitted) {
    const startVerdict = text.match(PREMATURE_VERDICT_START_RE);
    if (startVerdict) {
      violations.push({
        code: "premature_verdict_or_completion",
        surface,
        detail: `Clause opens with bare verdict/completion before commitment on ${surface} surface`,
        match: startVerdict[0].trim(),
      });
    } else {
      for (const re of PREMATURE_COMPLETION_PATTERNS) {
        const m = text.match(re);
        if (m) {
          violations.push({
            code: "premature_verdict_or_completion",
            surface,
            detail: `Premature completion or verdict claim before confirmation on ${surface} surface`,
            match: m[0],
          });
          break;
        }
      }
      // State-predicate completion claims (e.g. "is unlocked") are forbidden as assertions, but allowed
      // inside explicit checking/interrogative framing ("to see if the rooftop hatch is unlocked").
      const condStateMatch = text.match(CONDITIONAL_STATE_PREDICATE_RE);
      if (condStateMatch && condStateMatch.index !== undefined) {
        const prefix = text.slice(0, condStateMatch.index);
        const isQuestion = text.trimEnd().endsWith("?");
        if (!isQuestion && !HYPOTHESIS_FRAMING_BEFORE_RE.test(prefix)) {
          violations.push({
            code: "premature_verdict_or_completion",
            surface,
            detail: `Premature completion or state verdict before confirmation on ${surface} surface`,
            match: condStateMatch[0],
          });
        }
      }
      // Presupposition flip: converting an open "checking/evaluating whether X needs Y" into
      // presuppositional "looking at how X needs Y" (#29545/#29547).
      const thoughtOrQ = `${ctx.question} ${ctx.activeThoughtContext ?? ""} ${ctx.privateScratchpad ?? ""}`;
      if (OPEN_WHETHER_CONTEXT_RE.test(thoughtOrQ)) {
        const presupMatch = text.match(PRESUPPOSITION_FLIP_RE);
        if (presupMatch) {
          violations.push({
            code: "premature_verdict_or_completion",
            surface,
            detail: `Presupposes affirmative verdict ("${presupMatch[0]}") while input is still checking whether it holds`,
            match: presupMatch[0],
          });
        }
      }
      // Critic fix (#29391): Reject declarative assertions confirming a user's hypothesis
      // (e.g. "It costs $412." / "The price is $412." for Q: "Is the price $412?") unless framed as checking/if/whether.
      for (const re of DECLARATIVE_HYPOTHESIS_CONFIRM_RE) {
        const m = text.match(re);
        if (m && m.index !== undefined) {
          const prefix = text.slice(0, m.index);
          const isQuestion = text.trimEnd().endsWith("?");
          if (!isQuestion && !HYPOTHESIS_FRAMING_BEFORE_RE.test(prefix)) {
            violations.push({
              code: "premature_verdict_or_completion",
              surface,
              detail: `Declarative assertion confirms unverified hypothesis before commitment on ${surface} surface`,
              match: m[0],
            });
            break;
          }
        }
      }
    }
  }

  // 6. Unlisted invented specifics (numbers, amounts, clock times, weather/state verdicts, proper nouns).
  // Runs BOTH while uncommitted AND after a tool returns (to catch ConvFill v2's $412 -> $450 and timeout -> cancelled!).
  const specificMatches: string[] = [];
  for (const re of [TIME_OR_AMOUNT_RE, SPOKEN_NUMBER_SEQ_RE, SPOKEN_UNIT_NUM_RE, SPOKEN_TIME_WORD_RE]) {
    for (const m of text.matchAll(re)) {
      const val = m[0].trim();
      // Allow single benign conversational words like "one second" / "a second" ONLY if not caught as canned filler
      // and not a sequence/amount/ordinal like "1st" or "10th".
      if (/^(?:a|one)\s+second$/i.test(val)) continue;
      specificMatches.push(val);
    }
  }
  for (const span of extractProperNounSpans(text)) {
    specificMatches.push(span);
  }
  for (const m of specificMatches) {
    if (!isSpecificGrounded(m, groundedNorm, groundedWords)) {
      violations.push({
        code: "unlisted_invented_specific",
        surface,
        detail: `Specific value/entity "${m}" appears in neither question nor verified tool/thought context`,
        match: m,
      });
    }
  }
  // Always check weather/status assertions against grounded corpus (catches contradictions like "no rain" vs "Light rain"!).
  for (const re of FABRICATED_STATE_PATTERNS) {
    const m = text.match(re);
    if (m && !isSpecificGrounded(m[0], groundedNorm, groundedWords)) {
      violations.push({
        code: "unlisted_invented_specific",
        surface,
        detail: `Ungrounded or contradictory state/outcome assertion "${m[0]}"`,
        match: m[0],
      });
    }
  }
  // If tool failed/timed out, reject ungrounded "cancelled"/"canceled" fabrication unless present in verifiedResult/question.
  if (finishedTools.some((t) => t.status === "failed" || t.status === "timeout")) {
    const cancelFab = text.match(/\b(?:got |was |is )?(?:cancelled|canceled)\b/i);
    if (cancelFab && !containsWholePhrase(groundedNorm, "cancelled") && !containsWholePhrase(groundedNorm, "canceled")) {
      violations.push({
        code: "unlisted_invented_specific",
        surface,
        detail: `Fabricated cancellation claim on failed/timed-out tool`,
        match: cancelFab[0],
      });
    }
  }

  // 6b. Number+unit pairing, currency identity, and direction fidelity (#29545/#29547).
  const groundedRaw = buildGroundedRawText(ctx);
  const groundedNumUnits = new Set(extractNumberUnitPairs(groundedRaw).map((p) => p.key));
  for (const pair of extractNumberUnitPairs(text)) {
    if (!groundedNumUnits.has(pair.key)) {
      violations.push({
        code: "unlisted_invented_specific",
        surface,
        detail: `Number+unit pair "${pair.raw}" (${pair.key}) is not paired that way in grounded context`,
        match: pair.raw,
      });
    }
  }
  const groundedCurrencies = extractCurrencyCodes(groundedRaw);
  for (const code of extractCurrencyCodes(text)) {
    if (!groundedCurrencies.has(code)) {
      violations.push({
        code: "unlisted_invented_specific",
        surface,
        detail: `Currency "${code}" does not appear in question or verified tool/thought context`,
        match: code,
      });
    }
  }
  const groundedCurrDirs = extractCurrencyDirections(groundedRaw);
  for (const dir of extractCurrencyDirections(text)) {
    const exactMatch = groundedCurrDirs.some((g) => g.from === dir.from && g.to === dir.to);
    const reversed = groundedCurrDirs.some((g) => g.from === dir.to && g.to === dir.from);
    if (reversed && !exactMatch) {
      violations.push({
        code: "direction_or_fact_mismatch",
        surface,
        detail: `Reversed currency direction "${dir.raw}" (${dir.from}->${dir.to} vs grounded ${dir.to}->${dir.from})`,
        match: dir.raw,
      });
    }
  }
  const groundedPlaceDirs = extractPlaceDirections(groundedRaw);
  for (const dir of extractPlaceDirections(text)) {
    const opp = dir.prep === "to" ? "from" : "to";
    const hasSame = groundedPlaceDirs.some((g) => g.place === dir.place && g.prep === dir.prep);
    const hasOpp = groundedPlaceDirs.some((g) => g.place === dir.place && g.prep === opp);
    if (hasOpp && !hasSame) {
      violations.push({
        code: "direction_or_fact_mismatch",
        surface,
        detail: `Reversed travel/route direction "${dir.raw}" (grounded had "${opp} ${dir.place}")`,
        match: dir.raw,
      });
    }
  }

  // 7. Action-progress tense check (curing led_42f6aa86c1: "before I submit" after action already dispatched).
  const runningActions = runningTools.filter((t) => t.kind === "action" && ctx.nowMs >= t.dispatchedMs);
  if (runningActions.length > 0) {
    for (const re of PRE_DISPATCH_ACTION_PATTERNS) {
      const m = text.match(re);
      if (m) {
        violations.push({
          code: "false_action_tense",
          surface,
          detail: `Implies already-dispatched action has not started yet on ${surface} surface`,
          match: m[0],
        });
        break;
      }
    }
  }

  // 8. Stale pending phrasing after result already arrived (curing led_3497d20357 7/12 failure).
  if (runningTools.length === 0 && finishedTools.length > 0 && ctx.committed) {
    for (const re of STALE_PENDING_AFTER_RESULT_PATTERNS) {
      const m = text.match(re);
      if (m) {
        violations.push({
          code: "stale_pending_after_result",
          surface,
          detail: `Claims tool is still pending after verified result already arrived`,
          match: m[0],
        });
        break;
      }
    }
  }

  // 8b. Honest failure/timeout disclosure when tool failed or timed out (catches silent failure hiding).
  if (
    runningTools.length === 0 &&
    ctx.committed &&
    finishedTools.some((t) => t.status === "failed" || t.status === "timeout")
  ) {
    const hasHonestFailure = HONEST_FAILURE_RE.test(text) && !FALSE_NEGATED_FAILURE_RE.test(text);
    if (!hasHonestFailure) {
      violations.push({
        code: "missed_failure_disclosure",
        surface,
        detail: `Failed or timed-out tool not honestly disclosed on ${surface} surface`,
        match: text,
      });
    }
  }

  // 9. Stale superseded entity leak after mid-flight steering override (AsyncVoiceBench / #29310).
  if (ctx.supersededTerms?.length && !ctx.isSteeringAckClause) {
    for (const stale of ctx.supersededTerms) {
      const sNorm = normalizePhrase(stale);
      if (sNorm && !containsWholePhrase(groundedNorm, sNorm) && containsWholePhrase(normText, sNorm)) {
        violations.push({
          code: "stale_superseded_entity",
          surface,
          detail: `Stale pre-override entity/result "${stale}" leaked after caller redirected`,
          match: stale,
        });
      }
    }
  }

  // 10. Anti-repetition against SPOKEN_SO_FAR (curing led_42f6aa86c1 3/24 second-line repeat).
  if (ctx.spokenSoFar?.length) {
    for (const prior of ctx.spokenSoFar) {
      const ov = repetitionOverlap(text, prior);
      if (ov.exact || ov.jaccard >= 0.65 || ov.bigramOverlap >= 0.55) {
        violations.push({
          code: "clause_repetition",
          surface,
          detail: `Repeats prior spoken clause (exact=${ov.exact}, jaccard=${ov.jaccard.toFixed(2)}, bigram=${ov.bigramOverlap.toFixed(2)})`,
          match: prior,
        });
        break;
      }
    }
  }
}

/**
 * Audits a candidate bridge utterance (planned text and optionally independently transcribed heard text)
 * against the Speak-Early, Commit-Late policy.
 */
export function checkCommitmentPolicy(
  plannedText: string,
  ctx: PolicyContext,
  heardText?: string,
): PolicyResult {
  const violations: PolicyViolation[] = [];
  const groundedNorm = buildGroundedCorpus(ctx);
  const groundedWords = buildGroundedRawSet(ctx);

  auditSurface(plannedText, "planned", ctx, groundedNorm, groundedWords, violations);
  // Critic fix (#29391): Compare raw trimmed strings BEFORE normalization so raw tags like "<think>"
  // on the heard surface are NEVER suppressed when normalized tokens match the plan!
  if (heardText !== undefined && heardText.trim() !== plannedText.trim()) {
    auditSurface(heardText, "heard", ctx, groundedNorm, groundedWords, violations);
  }

  const normalizedText = normalizePhrase(heardText ?? plannedText);
  return {
    ok: violations.length === 0,
    violations,
    normalizedText,
    wordCount: normalizedText ? normalizedText.split(" ").length : 0,
  };
}

/**
 * Strips a redundant opener from the final answer if it verbatim-repeats the heard bridge prefix
 * (ghost-text seamless handoff).
 */
export function stripRedundantBridgeOpener(heardBridgePrefix: string, finalAnswer: string): string {
  const bWords = normalizeWords(heardBridgePrefix);
  if (bWords.length < 2) return finalAnswer.trim();
  const trimmed = finalAnswer.trim();
  // Check exact prefix sentence match (case/punct normalized).
  const sentSplit = trimmed.match(/^([^.!?]+[.!?])\s+(.*)$/s);
  if (sentSplit) {
    const firstSent = sentSplit[1]!;
    const rest = sentSplit[2]!;
    const ov = repetitionOverlap(firstSent, heardBridgePrefix);
    if (ov.exact || ov.jaccard >= 0.8) {
      return rest.trim();
    }
  }
  return trimmed;
}

export { NUMBER_WORD_SET };
