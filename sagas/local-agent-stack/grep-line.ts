// SPDX-License-Identifier: MIT
// Shared line clip for the default grep_search path (context lines off).

/**
 * Keep a default grep hit inside the line budget.
 * A match that already fits in the prefix keeps that prefix.
 * A query longer than the budget keeps the prefix too.
 * A windowed cut that lands inside a character drops that split half.
 */
export function clipGrepLine(line: string, query: string, maxChars = 180): string {
	if (maxChars <= 0) return "";
	if (line.length <= maxChars) return line;
	const at = query ? line.indexOf(query) : -1;
	if (at < 0 || at + query.length <= maxChars || query.length > maxChars) return line.slice(0, maxChars);
	if (query.length === maxChars) return query;
	const ellipsis = "…";
	if (maxChars <= ellipsis.length) return line.slice(at, at + maxChars);
	const budget = maxChars - ellipsis.length;
	let from = at;
	if (query.length < budget) {
		const spare = budget - query.length;
		from = at - Math.floor(spare / 2);
		if (from < 0) from = 0;
		const maxFrom = Math.max(0, line.length - budget);
		if (from > maxFrom) from = maxFrom;
		if (from > at) from = at;
		const queryEnd = at + query.length;
		if (from + budget < queryEnd) from = queryEnd - budget;
		if (from < 0) from = 0;
	}
	if (from === 0) return line.slice(0, maxChars);
	let end = from + budget;
	if (from < at && line.codePointAt(from - 1)! > 0xffff) from++;
	if (end > at + query.length && line.codePointAt(end - 1)! > 0xffff) end--;
	return ellipsis + line.slice(from, end);
}
