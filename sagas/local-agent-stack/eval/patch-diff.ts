// SPDX-License-Identifier: MIT

export function buildSimpleUnifiedDiff(relPath: string, beforeText: string, afterText: string): string {
	if (beforeText === afterText) return "";
	const a = beforeText.split("\n");
	const b = afterText.split("\n");
	let start = 0;
	while (start < a.length && start < b.length && a[start] === b[start]) start++;
	let endA = a.length;
	let endB = b.length;
	while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) {
		endA--;
		endB--;
	}
	const ctxBefore = Math.max(0, start - 3);
	const ctxAfterA = Math.min(a.length, endA + 3);
	const ctxAfterB = Math.min(b.length, endB + 3);
	const lines: string[] = [
		`--- a/${relPath}`,
		`+++ b/${relPath}`,
		`@@ -${ctxBefore + 1},${ctxAfterA - ctxBefore} +${ctxBefore + 1},${ctxAfterB - ctxBefore} @@`,
	];
	for (let i = ctxBefore; i < start; i++) lines.push(` ${a[i]}`);
	for (let i = start; i < endA; i++) lines.push(`-${a[i]}`);
	for (let i = start; i < endB; i++) lines.push(`+${b[i]}`);
	for (let i = endA; i < ctxAfterA; i++) lines.push(` ${a[i]}`);
	return lines.join("\n") + "\n";
}
