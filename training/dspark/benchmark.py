#!/usr/bin/env python3
"""Replay greedy MTP proposals; keep supplied browser costs separate from capture timings."""
import argparse
import hashlib
import json
import math
from pathlib import Path

WIDTHS = range(2, 9)


def number(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    if value < 0 or (positive and value == 0):
        raise ValueError(f'{name} must be {"positive" if positive else "nonnegative"}')
    return value


def tokens(values):
    if not isinstance(values, list) or not values or any(type(t) is not int or not 0 <= t <= 0xffffffff for t in values):
        raise ValueError('Token arrays must contain nonnegative integer IDs')
    return values


def provenance(source):
    if not isinstance(source, dict) or source.get('kind') not in ('synthetic', 'captured') or not isinstance(source.get('description'), str) or not source['description'].strip():
        raise ValueError('Trace needs synthetic/captured provenance and description')
    if source.get('timing_backend') not in ('none', 'native_mlx', 'chrome_webgpu'):
        raise ValueError('Declare the timing backend explicitly')


def evaluate(trace, browser_costs=None):
    if type(trace.get('version')) is not int or trace['version'] != 1:
        raise ValueError('Expected trace version1')
    provenance(trace.get('source'))
    target = tokens(trace['target_tokens'])
    drafts = trace['drafts']
    n = len(target)
    if not isinstance(drafts, list) or len(drafts) != n:
        raise ValueError('Need proposals for every committed target position')
    for row in drafts:
        if len(tokens(row)) < 8:
            raise ValueError('Need at least8 proposals per position')
    timing = trace.get('timings')
    if timing is not None:
        if trace['source']['timing_backend'] == 'none':
            raise ValueError('Timings require a declared capture backend')
        for name in ('baseline_ms', 'draft_ms', 'commit_ms'):
            if name == 'commit_ms' and name not in timing:
                continue
            values = timing[name]
            if not isinstance(values, list) or len(values) != n:
                raise ValueError(f'{name} needs one measurement per position')
            for v in values:
                number(v, name, positive=name == 'baseline_ms')
        for k in WIDTHS:
            values = timing['verify_ms'][str(k)]
            if not isinstance(values, list) or len(values) != n:
                raise ValueError('verify_ms needs every width and position')
            for v in values:
                number(v, 'verify_ms', positive=True)
    if browser_costs is not None:
        if browser_costs.get('source', {}).get('kind') != 'chrome_webgpu' or not isinstance(browser_costs['source'].get('description'), str) or not browser_costs['source']['description'].strip():
            raise ValueError('Browser calibration must identify its Chrome capture')
        number(browser_costs['baseline_token_ms'], 'baseline_token_ms', positive=True)
        for k in WIDTHS:
            cost = browser_costs['by_k'][str(k)]
            for name in ('draft_ms', 'verify_ms', 'commit_ms'):
                number(cost[name], name, positive=name == 'verify_ms')

    commit_times = timing.get('commit_ms') if timing is not None else None
    results = []
    for k in WIDTHS:
        pos = accepted = evaluated = blocks = 0
        total_ms = verify_ms = 0.0
        survival_hits = [0] * k
        survival_trials = [0] * k
        emitted = []
        while pos < n:
            remaining = n - pos
            matched = 0
            while matched < min(k, remaining) and drafts[pos][matched] == target[pos + matched]:
                matched += 1
            count = min(matched + 1, remaining)
            # Only the accepted prefix is a valid reference path. Later proposals are discarded.
            emitted.extend(drafts[pos][:matched])
            if matched < remaining:
                emitted.append(target[pos + matched])
            accepted += matched
            evaluated += min(matched + 1, k, remaining)
            for j in range(k):
                if remaining > j:
                    survival_trials[j] += 1
                    survival_hits[j] += int(matched > j)
            if timing is not None:
                v = timing['verify_ms'][str(k)][pos]
                verify_ms += v
                commit_ms = commit_times[pos] if commit_times is not None else 0
                total_ms += timing['draft_ms'][pos] + v + commit_ms
            blocks += 1
            pos += count
        result = {
            'k': k, 'blocks': blocks, 'reference_replay_match': emitted == target,
            'accepted_draft_tokens': accepted, 'proposed_draft_tokens': blocks * k,
            'mean_accepted_tokens_per_step': accepted / blocks,
            'mean_committed_tokens_per_step': n / blocks,
            'conditional_acceptance_rate': accepted / evaluated,
            'draft_utilization': accepted / (blocks * k),
            'prefix_survival': [h / t if t else None for h, t in zip(survival_hits, survival_trials)],
            'total_replay_ms': total_ms if timing is not None else None,
            'mean_target_verify_ms': verify_ms / blocks if timing is not None else None,
            'replayed_tok_s': n * 1000 / total_ms if timing is not None else None,
            'replayed_speedup': sum(timing['baseline_ms']) / total_ms if timing is not None else None,
            'projected_browser_tok_s': None, 'projected_browser_speedup': None,
        }
        if browser_costs is not None:
            c = browser_costs['by_k'][str(k)]
            block_ms = c['draft_ms'] + c['verify_ms'] + c['commit_ms']
            result['projected_browser_tok_s'] = (n / blocks) * 1000 / block_ms
            result['projected_browser_speedup'] = (n / blocks) * browser_costs['baseline_token_ms'] / block_ms
        results.append(result)
    return {'version': 1, 'source': trace['source'], 'tokens': n, 'results': results,
            'browser_calibration': browser_costs,
            'scope': 'Reference trace replay, not a live model or browser throughput measurement. Browser numbers use supplied calibration and observed prefix yield; no independent-acceptance assumption.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', required=True, type=Path)
    parser.add_argument('--browser-costs', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    try:
        raw = args.trace.read_bytes()
        calibration = args.browser_costs.read_bytes() if args.browser_costs else None
        report = evaluate(json.loads(raw), json.loads(calibration) if calibration is not None else None)
        report['trace_sha256'] = hashlib.sha256(raw).hexdigest()
        report['browser_calibration_sha256'] = hashlib.sha256(calibration).hexdigest() if calibration is not None else None
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps({'out': str(args.out), 'tokens': report['tokens'], 'widths': list(WIDTHS)}))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f'Invalid benchmark input: {exc}\n')


if __name__ == '__main__':
    main()
