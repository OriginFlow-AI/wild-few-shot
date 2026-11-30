"""Freeze160/8/8 people and nested10/20/40/80/160 using metadata only."""
import argparse, hashlib, json
from pathlib import Path
from collections import Counter, defaultdict

def make_split(dataset, seed=43):
    features=defaultdict(set);test7=set()
    for e in dataset['entries']:
        features[e['subject']].add(e['stage'])
        if e['stage']=='mix-test-7':test7.add(e['subject'])
    if len(features)!=176:raise ValueError('Expected frozen population of exactly176 paired people')
    stages=set().union(*features.values());freq=Counter(s for v in features.values() for s in v)
    rank=lambda p:hashlib.sha256(f'{seed}:{p}'.encode()).hexdigest()
    pool=set(features);roles={'val':[],'test':[]}
    for _ in range(8):
        for role in ('val','test'):
            covered=set().union(*(features[p] for p in roles[role])) if roles[role] else set()
            candidates=[p for p in pool&test7 if all(sum(s in features[q] for q in pool-{p})>=2 for s in features[p])]
            if not candidates:raise ValueError('Insufficient independent holdout support')
            missing=stages-covered
            chosen=min(candidates,key=lambda p:(-sum(1/freq[s] for s in features[p]&missing),rank(p)))
            roles[role].append(chosen);pool.remove(chosen)
    train=[];uncovered=set().union(*(features[p] for p in pool))
    while uncovered:
        chosen=min(pool,key=lambda p:(-sum(1/freq[s] for s in features[p]&uncovered),rank(p)))
        train.append(chosen);pool.remove(chosen);uncovered-=features[chosen]
    train.extend(sorted(pool,key=rank))
    if len(train)!=160:raise AssertionError('Training population accounting')
    subsets={str(n):train[:n] for n in (10,20,40,80,160)}
    def coverage(people):
        return dict(people=len(people),stage_people={s:sum(s in features[p] for p in people) for s in sorted(stages)},missing_stages=sorted(stages-set().union(*(features[p] for p in people))))
    return dict(schema='task103-176-nested-people-v1',seed=seed,train=train,**roles,subsets=subsets,
                coverage={**{k:coverage(v) for k,v in subsets.items()},**{k:coverage(v) for k,v in roles.items()}},
                policy='Metadata-only stage coverage, seeded ties; holdouts have paired Test7 support; same people for all model seeds and both arms',Test_waveform_reads=0)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError('Refuse overwriting a frozen split')
    result=make_split(json.loads(a.dataset.read_text()));result.update(dataset_path=str(a.dataset.resolve()),dataset_sha256=hashlib.sha256(a.dataset.read_bytes()).hexdigest())
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result['coverage'],ensure_ascii=False,indent=2))
if __name__=='__main__':main()
