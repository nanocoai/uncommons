// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Optional on-device speech for the duplex bench: Chrome's Web Speech API with
// processLocally (audio never leaves the machine) for the user's words, and a
// local speechSynthesis voice for the reply. A stand-in until our own speech
// model exists. Never falls back to cloud recognition.

// The on-device Web Speech API is newer than the DOM typings.
type Recognition = EventTarget & {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  processLocally?: boolean;
  start(): void;
  stop(): void;
  abort(): void;
  onresult: ((e: { resultIndex: number; results: ArrayLike<ArrayLike<{ transcript: string }> & { isFinal: boolean }> }) => void) | null;
  onend: (() => void) | null;
  onerror: ((e: { error: string }) => void) | null;
};
type RecognitionCtor = {
  new (): Recognition;
  available?: (o: { langs: string[]; processLocally: boolean }) => Promise<string>;
  install?: (o: { langs: string[]; processLocally: boolean }) => Promise<boolean>;
};

export type SpeechIO = {
  /** What the user said since the last call (final plus pending interim text). */
  takeUtterance(): string;
  /** Speak reply text as it streams in, one finished sentence at a time. */
  feed(delta: string): void;
  /** Speak whatever is left, then call done once nothing is queued or playing. */
  finish(done: () => void): void;
  /** Stop speaking at once (barge-in) and drop queued text. */
  cancel(): void;
  /** True while a reply is queued or playing. */
  speaking(): boolean;
  close(): void;
  note: string;
};

const LANG = "en-US";

/** Start on-device recognition and pick a local voice; throws with a plain reason if either is missing. */
export async function createOnDeviceSpeech(onNote: (note: string) => void): Promise<SpeechIO> {
  const w = globalThis as unknown as { SpeechRecognition?: RecognitionCtor; webkitSpeechRecognition?: RecognitionCtor };
  const Ctor = w.SpeechRecognition ?? w.webkitSpeechRecognition;
  if (!Ctor) throw new Error("This browser has no speech recognition.");
  if (!Ctor.available) throw new Error("This Chrome cannot recognize speech on-device (needs processLocally support).");
  const opts = { langs: [LANG], processLocally: true };
  let state = await Ctor.available(opts);
  if (state === "downloadable" || state === "downloading") {
    onNote("Downloading the on-device speech model…");
    if (!Ctor.install || !(await Ctor.install(opts))) throw new Error("Chrome could not install the on-device speech model.");
    state = await Ctor.available(opts);
  }
  if (state !== "available") throw new Error(`On-device speech recognition is ${state} for ${LANG}.`);

  const voices = await new Promise<SpeechSynthesisVoice[]>((resolve) => {
    const now = speechSynthesis.getVoices();
    if (now.length) return resolve(now);
    speechSynthesis.addEventListener("voiceschanged", () => resolve(speechSynthesis.getVoices()), { once: true });
    setTimeout(() => resolve(speechSynthesis.getVoices()), 1500);
  });
  const local = voices.filter((v) => v.localService);
  const voice = local.find((v) => v.lang === LANG && v.default) ?? local.find((v) => v.lang.startsWith("en")) ?? local[0];
  if (!voice) throw new Error("No on-device speech voice is installed.");

  // Results keep their index for the whole recognition session, and an interim result can
  // be taken at one turn boundary and finalized after it. So track, per index, how many words
  // each turn already took, and hand out only the words after that (osprey, art_1f2260a8c6).
  let texts: string[] = [];
  let takenWords: number[] = [];
  let carry = "";
  let live = true;
  const words = (t: string) => t.trim().split(/\s+/).filter(Boolean);
  const drain = () => {
    let out = carry;
    carry = "";
    texts.forEach((t, i) => {
      const w = words(t);
      const from = takenWords[i] ?? 0;
      if (w.length > from) out += " " + w.slice(from).join(" ");
      takenWords[i] = Math.max(from, w.length);
    });
    return out;
  };
  const rec = new Ctor();
  rec.lang = LANG;
  rec.continuous = true;
  rec.interimResults = true;
  rec.processLocally = true;
  rec.onresult = (e) => {
    if (e.results.length < texts.length) {
      texts.length = e.results.length;
      takenWords.length = e.results.length;
    }
    for (let i = e.resultIndex; i < e.results.length; i++) texts[i] = e.results[i][0].transcript;
  };
  rec.onerror = (e) => { if (e.error !== "no-speech" && e.error !== "aborted") onNote(`speech recognition: ${e.error}`); };
  rec.onend = () => {
    // Chrome ends continuous sessions on its own; indices restart, so keep untaken words and listen again.
    carry = drain();
    texts = [];
    takenWords = [];
    if (live) rec.start();
  };
  rec.start();

  let pending = "";
  let queued = 0;
  // speechSynthesis.cancel() fires onerror/onend on cancelled utterances asynchronously.
  // Tag each utterance with the turn it belongs to, so late events can't end the next turn.
  let gen = 0;
  let onIdle: (() => void) | null = null;
  const idle = () => {
    if (queued === 0 && onIdle) { const f = onIdle; onIdle = null; f(); }
  };
  const say = (text: string) => {
    const t = text.trim();
    if (!t) return;
    const u = new SpeechSynthesisUtterance(t);
    u.voice = voice;
    u.lang = voice.lang;
    queued++;
    const g = gen;
    u.onend = u.onerror = () => { if (g !== gen) return; queued = Math.max(0, queued - 1); idle(); };
    speechSynthesis.speak(u);
  };

  const io: SpeechIO = {
    note: `on-device: recognition ${LANG}, voice ${voice.name}`,
    takeUtterance() {
      return drain().replace(/\s+/g, " ").trim();
    },
    feed(delta) {
      pending += delta;
      const m = /^([\s\S]*[.!?])(\s[\s\S]*)?$/.exec(pending);
      if (m) { say(m[1]); pending = m[2] ?? ""; }
    },
    finish(done) {
      say(pending);
      pending = "";
      onIdle = done;
      idle();
    },
    cancel() {
      pending = "";
      onIdle = null;
      queued = 0;
      gen++;
      speechSynthesis.cancel();
    },
    speaking: () => queued > 0 || pending.trim() !== "",
    close() {
      live = false;
      io.cancel();
      rec.onend = null;
      rec.abort();
    },
  };
  return io;
}
