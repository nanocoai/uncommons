// SPDX-License-Identifier: Apache-2.0
// bun sagas/live-voice/codec/test-talker-v9-numbers.ts
import assert from "node:assert/strict";
import { FirstCommaOrSentChunker, sanitizeForSpeech } from "./talker-v9/adapter.ts";

// Check text upstream of Phonon. Its terminal pronunciation is sensitive to whether a
// short count arrives as digits or words. A split must never normalize a partial token.
const cases = [
	["0.", "zero."],
	["The answer is 7.", "The answer is seven."],
	["The limit is 50!", "The limit is fifty!"],
	["Did you say 42?", "Did you say forty-two?"],
	["Total count is 89.", "Total count is eighty-nine."],
	["There were 19. I kept 3.", "There were nineteen. I kept three."],
	["I kept 7 cards.", "I kept 7 cards."],
	["It was 7", "It was 7"],
	["The reading is 125.", "The reading is one hundred twenty-five."],
	["The count is 16,000.", "The count is sixteen thousand."],
	["Since 2012.", "Since 2012."],
	["Use v1.7.", "Use version 1 point 7."],
	["Version 2.4.10.", "Version 2 point 4 point 10."],
	["Retry task_7.", "Retry task 7."],
	...["3:45.", "1.5.", "$42.", "€12.", "05.", "4/7.", "A24.", "-12.", "3+4."].map(x => [x, x] as const),
] as const;

const chunker = new FirstCommaOrSentChunker();
for (const [raw, expected] of cases) {
	assert.equal(sanitizeForSpeech(raw), expected, raw);
	for (let i = 0; i <= raw.length; i++) {
		chunker.reset();
		const chunks = [...chunker.push(raw.slice(0, i)), ...chunker.push(raw.slice(i)), chunker.flush()];
		const text = chunks.flatMap(c => c ? [c.text] : []).join(" ");
		assert.equal(text, expected, raw + " split at " + i);
	}
}
console.log(cases.length, "terminal number cases passed at every split");
