"""Validate #19077 counters on top of Sedge's art_937e03c4ed checker."""
import copy
import json
from pathlib import Path
import sys

from check_idle_base import STAGES, check as check_lifecycle, require

TABS = ('A', 'B')
WAKE = ('timerCallbackCount', 'fetchStartCount', 'tabShareSendCount', 'tabShareReceiveCount')
DESTROY = ('runtimeDestroyCount', 'deviceDestroyCount')


def check(receipt):
    report = check_lifecycle(receipt)
    samples = {tab: [receipt[stage][tab]['lifecycle'] for stage in STAGES] for tab in TABS}
    ids = set()
    teardown_at = samples[report['owner']][2]['lastUnloadAt']
    teardown = {}
    quiet_deltas = {}
    for tab, tab_samples in samples.items():
        identity = tab_samples[0].get('runtimeInstanceId')
        epoch = tab_samples[0].get('counterResetEpoch')
        require(type(identity) is str and bool(identity.strip()) and identity not in ids,
                f'{tab}: missing or duplicate runtime instance')
        ids.add(identity)
        require(type(epoch) is int and epoch >= 0, f'{tab}: invalid counter epoch')
        activity = []
        for stage, sample in zip(STAGES, tab_samples):
            require(sample.get('runtimeInstanceId') == identity, f'{stage}/{tab}: instance changed')
            e = sample.get('counterResetEpoch')
            require(type(e) is int and e == epoch, f'{stage}/{tab}: counter epoch changed')
            a = sample.get('activity')
            require(type(a) is dict and all(type(a.get(k)) is int and 0 <= a[k] <= 2**53-1
                                           for k in (*WAKE, *DESTROY)),
                    f'{stage}/{tab}: missing or invalid activity counter')
            if activity:
                require(all(a[k] >= activity[-1][k] for k in (*WAKE, *DESTROY)),
                        f'{stage}/{tab}: counter decreased')
            activity.append(a)
        require(tab_samples[1]['sampledAt'] < teardown_at <= tab_samples[2]['sampledAt'],
                f'{tab}: samples do not bracket owner teardown')
        armed, poll, unloaded, quiet = activity
        require(all(poll[k] == armed[k] for k in DESTROY), f'{tab}: early destruction')
        expected = int(tab == report['owner'])
        teardown[tab] = {k: unloaded[k] - poll[k] for k in DESTROY}
        require(all(v == expected for v in teardown[tab].values()), f'{tab}: wrong destroy delta')
        quiet_deltas[tab] = {k: quiet[k] - unloaded[k] for k in (*WAKE, *DESTROY)}
        require(not any(quiet_deltas[tab].values()), f'{tab}: activity during quiet window')
    # This proves counter observations, not the probe implementation, provenance or watts.
    del report['wakeupsProven'], report['deviceDestructionProven']
    return {**report, 'observedDestroyDeltas': teardown, 'observedQuietDeltas': quiet_deltas}


def fixture():
    out = {'http': dict.fromkeys(TABS, 200)}
    for idx, stage in enumerate(STAGES):
        out[stage] = {}
        for offset, tab in enumerate(TABS):
            owner = tab == 'A'
            loaded = owner and idx < 2
            unloaded = int(owner and idx >= 2)
            out[stage][tab] = {'lifecycle': dict(
                sampledAt=(100, 400, 650, 1400)[idx] + offset,
                ownsModel=owner, localRuntimeLoaded=loaded, localResidentGpuBufferBytes=1024 if loaded else 0,
                activeLocalOps=0, activeRequests=0, loadCount=int(owner), unloadCount=unloaded,
                idleUnloadCount=unloaded, idleDeadlineAt=600 if loaded else None,
                idleTimerState='armed' if loaded else 'inactive', lastUnloadAt=601 if unloaded else None,
                lastUnloadReason='idle' if unloaded else None, runtimeInstanceId=f'fixture-{tab}',
                counterResetEpoch=7 + offset,
                activity={**dict.fromkeys(WAKE, 5 + min(idx, 2)), **dict.fromkeys(DESTROY, 3 + unloaded)})}
    return out


def selfcheck():
    good = fixture()
    assert check(good)['owner'] == 'A'
    swapped = {**good, **{s: {a: good[s][b] for a, b in zip(TABS, reversed(TABS))} for s in STAGES}}
    assert check(swapped)['owner'] == 'B'
    cases = [
        ('quiet', 'A', 'runtimeInstanceId', 'reloaded'),
        ('quiet', 'A', 'counterResetEpoch', 8), ('quiet', 'A', 'counterResetEpoch', True),
        ('quiet', 'A', 'activity', None), ('unloaded', 'B', 'sampledAt', 600),
        ('poll', 'B', 'sampledAt', 602), ('quiet', 'B', 'sampledAt', 1400),
        ('poll', 'A', 'runtimeDestroyCount', 4), ('unloaded', 'A', 'runtimeDestroyCount', 3),
        ('unloaded', 'A', 'deviceDestroyCount', 5), ('unloaded', 'B', 'deviceDestroyCount', 4),
        ('quiet', 'B', 'runtimeDestroyCount', 4), ('quiet', 'A', 'timerCallbackCount', 6),
        ('quiet', 'A', 'deviceDestroyCount', 2**53),
        *[('quiet', 'B', k, 8) for k in WAKE],
    ]
    rejected = 0
    def reject(trial):
        nonlocal rejected
        try:
            check(trial)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError('damaged receipt passed')
    for stage, tab, key, value in cases:
        trial = copy.deepcopy(good)
        sample = trial[stage][tab]['lifecycle']
        (sample['activity'] if key in (*WAKE, *DESTROY) else sample)[key] = value
        reject(trial)
    for removed_key in ('activity', 'counterResetEpoch', 'runtimeInstanceId'):
        trial = copy.deepcopy(good)
        del trial['armed']['A']['lifecycle'][removed_key]
        reject(trial)
    trial = copy.deepcopy(good)
    for stage in STAGES:
        trial[stage]['B']['lifecycle']['runtimeInstanceId'] = 'fixture-A'
    reject(trial)
    print(json.dumps({'syntheticValid': 2, 'syntheticRejected': rejected, 'fixtureResult': check(good)}, sort_keys=True))


if __name__ == '__main__':
    if sys.argv[1:] == ['--selfcheck']:
        selfcheck()
    else:
        try:
            print(json.dumps(check(json.loads(Path(sys.argv[1]).read_text())), sort_keys=True))
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            print(f'invalid observation: {exc}', file=sys.stderr)
            sys.exit(1)
