"""Tighten Sorrel's art_f09e5d042e for a shared-window receipt."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from check_idle_activity import STAGES, check as check_activity, fixture, require


def check(receipt):
    report = check_activity(receipt)
    proxy = 'B' if report['owner'] == 'A' else 'A'
    proxy_obs = [receipt[stage][proxy]['lifecycle'] for stage in STAGES]
    require(all(proxy_obs[0][key] == s[key] for s in proxy_obs[1:]
                for key in ('loadCount', 'unloadCount', 'idleUnloadCount')),
            'proxy lifecycle counts changed during receipt')
    start = max(receipt['unloaded'][tab]['lifecycle']['sampledAt'] for tab in 'AB')
    end = min(receipt['quiet'][tab]['lifecycle']['sampledAt'] for tab in 'AB')
    require(end - start >= 750, 'less than 750 ms of shared quiet observation')
    pending = {}
    for tab in 'AB':
        pending[tab] = {}
        for stage in ('unloaded', 'quiet'):
            count = receipt[stage][tab]['lifecycle'].get('activeModelTimerCount')
            require(type(count) is int and count == 0, f'{stage}/{tab}: expected zero pending model timers')
            pending[tab][stage] = count
    return {**report, 'sharedQuietSampleSpanMs': end - start,
            'observedPendingModelTimers': pending}


def controls():
    good = fixture()
    good['quiet']['A']['lifecycle']['sampledAt'] += 1
    yield 'shared-750-ms', good, True
    swapped = {**good, **{s: {a: good[s][b] for a, b in zip('AB', 'BA')} for s in STAGES}}
    yield 'other-owner', swapped, True
    yield 'shared-749-ms', fixture(), False
    disjoint = deepcopy(good)
    disjoint['unloaded']['B']['lifecycle']['sampledAt'] = 1500
    disjoint['quiet']['B']['lifecycle']['sampledAt'] = 2250
    yield 'disjoint-quiet-spans', disjoint, False
    for counter in ('loadCount', 'unloadCount', 'idleUnloadCount'):
        mutated = deepcopy(good)
        for stage in ('unloaded', 'quiet'):
            mutated[stage]['B']['lifecycle'][counter] += 1
        yield f'changed-proxy-{counter}', mutated, False


def selfcheck():
    out = {}
    for name, receipt, accepted in controls():
        for stage in ('unloaded', 'quiet'):
            for tab in 'AB':
                receipt[stage][tab]['lifecycle']['activeModelTimerCount'] = 0
        check_activity(receipt)  # each is accepted by the exact prior checker
        try:
            check(receipt)
        except ValueError as exc:
            assert not accepted, (name, exc)
            out[name] = str(exc)
        else:
            assert accepted, name
            out[name] = 'accepted'
    print(json.dumps(out, sort_keys=True))


if __name__ == '__main__':
    if sys.argv[1:] == ['--selfcheck']:
        selfcheck()
    else:
        try:
            print(json.dumps(check(json.loads(Path(sys.argv[1]).read_text())), sort_keys=True))
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            print(f'invalid observation: {exc}', file=sys.stderr)
            sys.exit(1)
