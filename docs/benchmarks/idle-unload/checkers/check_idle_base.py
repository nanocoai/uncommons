import copy
import json
from pathlib import Path
import sys

STAGES = ('armed', 'poll', 'unloaded', 'quiet')
COUNTERS = ('loadCount', 'unloadCount', 'idleUnloadCount')
NUMBERS = (*COUNTERS, 'sampledAt', 'localResidentGpuBufferBytes', 'activeLocalOps', 'activeRequests')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check(receipt):
    require(receipt['http'] == {'A': 200, 'B': 200}, 'both tabs must return HTTP 200')
    samples = {}
    for phase in STAGES:
        for tab in ('A', 'B'):
            where = f'{phase}/{tab}'
            v = receipt[phase][tab].get('lifecycle')
            require(isinstance(v, dict), f'{where}: no public lifecycle object')
            require(all(type(v.get(k)) is int and v[k] >= 0 for k in NUMBERS), f'{where}: missing or invalid count')
            require(all(type(v.get(k)) is bool for k in ('ownsModel', 'localRuntimeLoaded')), f'{where}: missing ownership state')
            require(v['activeLocalOps'] == v['activeRequests'] == 0, f'{where}: work in flight')
            samples[phase, tab] = v
    owners = [t for t in ('A', 'B') if samples['armed', t]['ownsModel']]
    require(len(owners)==1, 'expected exactly one owner before idle unload')
    owner = owners[0]
    proxy = 'B' if owner == 'A' else 'A'
    armed, poll, unloaded, quiet = (samples[phase, owner] for phase in STAGES)
    deadline = armed.get('idleDeadlineAt')
    require(type(deadline) is int and armed['sampledAt'] < poll['sampledAt'] < deadline, 'missing deadline or probes did not bracket an armed poll')
    for v in (armed, poll):
        require(v['ownsModel'] and v['localRuntimeLoaded'] and v['localResidentGpuBufferBytes'] > 0, 'owner has no local resident model before unload')
        require(v['idleTimerState']=='armed' and v.get('idleDeadlineAt')==deadline, 'idle deadline changed while polling')
    for phase in ('armed','poll'):
        v=samples[phase,proxy]
        require(not v['ownsModel'] and not v['localRuntimeLoaded'] and v['localResidentGpuBufferBytes']==0, 'proxy loaded its own model')
    require(all(poll[k]==armed[k] for k in COUNTERS), 'lifecycle counts changed while armed')
    ended = unloaded.get('lastUnloadAt')
    require(type(ended) is int and deadline <= ended <= unloaded['sampledAt'], 'unload did not follow the observed deadline')
    reason = unloaded.get('lastUnloadReason')
    require(isinstance(reason, str) and reason.lower() == 'idle', 'unload reason is not idle')
    require(unloaded['loadCount']==armed['loadCount'] and all(unloaded[k]-armed[k]==1 for k in ('unloadCount','idleUnloadCount')), 'expected one idle unload with no intervening owner reload')
    for tab in ('A','B'):
        a,b,c,d=(samples[phase,tab] for phase in STAGES)
        require(a['sampledAt'] < b['sampledAt'] < c['sampledAt'] and d['sampledAt']-c['sampledAt']>=750, f'{tab}: insufficient per-tab observation window')
        for v in (c,d):
            require(not v['localRuntimeLoaded'] and v['localResidentGpuBufferBytes']==0, f'{tab}: local runtime still resident')
        require(all(c[k]==d[k] for k in COUNTERS), f'{tab}: lifecycle changed during quiet window')
    return {'owner':owner,'ownerIdleUnloads':unloaded['idleUnloadCount']-armed['idleUnloadCount'],'quietSampleSpanMs':{t:samples['quiet',t]['sampledAt']-samples['unloaded',t]['sampledAt'] for t in ('A','B')},'wakeupsProven':False,'deviceDestructionProven':False}


def selfcheck():
    def snap(at, owner=False, loaded=False, count=0, deadline=None, ended=None, shared=0):
        return {'lifecycle':dict(sampledAt=at,ownsModel=owner,localRuntimeLoaded=loaded,localResidentGpuBufferBytes=1024 if loaded else 0,residentGpuBufferBytes=1024 if loaded else shared,activeLocalOps=0,activeRequests=0,loadCount=int(owner),unloadCount=count,idleUnloadCount=count,idleDeadlineAt=deadline,idleTimerState='armed' if deadline else 'inactive',lastUnloadAt=ended,lastUnloadReason='idle' if ended else None)}
    good=dict(http={'A':200,'B':200},armed={'A':snap(100,True,True,deadline=600),'B':snap(101,shared=1024)},poll={'A':snap(400,True,True,deadline=600),'B':snap(401,shared=1024)},unloaded={'A':snap(650,True,count=1,ended=601),'B':snap(651)},quiet={'A':snap(1400,True,count=1,ended=601),'B':snap(1401)})
    print(json.dumps(check(good),sort_keys=True))
    swapped={**good, **{stage:{'A':good[stage]['B'],'B':good[stage]['A']} for stage in STAGES}}
    assert check(swapped)['owner']=='B'
    mutations=[('armed','A','lifecycle',None),('poll','A','idleDeadlineAt',601),('armed','B','localRuntimeLoaded',True),('unloaded','A','lastUnloadReason','manual'),('unloaded','A','idleUnloadCount',0),('unloaded','A','localResidentGpuBufferBytes',1),('quiet','B','sampledAt',1400),('quiet','B','loadCount',1),('quiet','A','activeRequests',1)]
    for phase,tab,field,value in mutations:
        trial=copy.deepcopy(good)
        if field=='lifecycle': trial[phase][tab]={}
        else: trial[phase][tab]['lifecycle'][field]=value
        try: check(trial)
        except ValueError: continue
        raise AssertionError(f'missed {phase}/{tab}/{field}')
    live = copy.deepcopy(good)
    live['unloaded']['A']['lifecycle']['lastUnloadReason'] = 'Idle'
    assert check(live)['owner'] == 'A'
    manual = copy.deepcopy(live)
    manual['unloaded']['A']['lifecycle']['lastUnloadReason'] = 'Manual'
    try:
        check(manual)
    except ValueError:
        pass
    else:
        raise AssertionError('missed manual unload reason')
    print(json.dumps({'syntheticValid':3,'syntheticRejected':len(mutations)+1,'liveIdleSpellingAccepted':True}))


if __name__=='__main__':
    if sys.argv[1:] == ['--selfcheck']: selfcheck()
    else:
        try: print(json.dumps(check(json.loads(Path(sys.argv[1]).read_text())),sort_keys=True))
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
            print(f'invalid observation: {e}',file=sys.stderr)
            sys.exit(1)
