"""Real-data off-policy evaluation, fixed slot in Open Bandit Dataset.
No full-slate or user-level causal claim. Run from portfolio root.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parent
COLS=['timestamp','item_id','position','click','propensity_score']+[f'user_feature_{i}' for i in range(4)]
FEATURES=COLS[5:]
DAY_TRAIN='2019-11-27'
DAY_TEST='2019-11-29'

def load(path):
    chunks=[]
    for chunk in pd.read_csv(path,usecols=COLS,chunksize=200000):
        chunk=chunk.loc[chunk.position==1].copy()
        chunk['hour']=chunk.timestamp.str[:13]
        chunk['day']=chunk.timestamp.str[:10]
        chunks.append(chunk.drop(columns=['timestamp','position']))
    d=pd.concat(chunks,ignore_index=True)
    assert d.click.isin([0,1]).all() and d.propensity_score.between(0,1,inclusive='right').all()
    return d

def design(d,actions):
    x=d[FEATURES].astype(str).copy()
    x['item']=np.asarray(actions).astype(str)
    for c in FEATURES:
        x[c+'_item']=x[c]+'|'+x['item']
    return x

def fit(d):
    enc=OneHotEncoder(handle_unknown='ignore',dtype=np.float64)
    X=enc.fit_transform(design(d,d.item_id))
    model=LogisticRegression(C=.1,max_iter=300)
    model.fit(X,d.click)
    return enc,model

def predictions(d,items,enc,model):
    # Repeated categorical contexts share identical predictions.
    x=d[FEATURES].astype(str)
    unique=x.drop_duplicates().reset_index(drop=True)
    keys=pd.MultiIndex.from_frame(unique)
    ix=keys.get_indexer(pd.MultiIndex.from_frame(x))
    assert (ix>=0).all()
    q=np.column_stack([model.predict_proba(enc.transform(design(unique,np.full(len(unique),a))))[:,1] for a in items])
    return q[ix]

def stats(d,q,items,mixture):
    n=len(d); k=len(items)
    a=np.searchsorted(items,d.item_id.to_numpy()); assert (items[a]==d.item_id).all()
    y=d.click.to_numpy(float); p=d.propensity_score.to_numpy(float)
    best=q.argmax(axis=1)
    w=((1-mixture)/k+mixture*(a==best))/p
    direct=(1-mixture)*q.mean(axis=1)+mixture*q[np.arange(n),best]
    dr=direct+w*(y-q[np.arange(n),a])
    ips=w*y
    # Block aggregates permit resampling shared temporal shocks, not known users.
    frame=pd.DataFrame(dict(hour=d.hour.to_numpy(),n=np.ones(n),ips=ips,weight=w,dr=dr,dm=direct,click=y,clipped_dr=direct+np.minimum(w,10)*(y-q[np.arange(n),a])))
    block=frame.groupby('hour').sum()
    totals=block.sum()
    metrics={m:float(totals[m]/n) for m in ['ips','dr','dm','click','clipped_dr']}
    metrics['snips']=float(totals.ips/totals.weight)
    metrics.update(n=n,clicks=int(y.sum()),ess=float(w.sum()**2/(w@w)),max_weight=float(w.max()),mean_weight=float(w.mean()),weight_p99=float(np.quantile(w,.99)),min_propensity=float(p.min()))
    return metrics,block

def interval(block,method='dr',paired=None,seed=42):
    # Approximate hour-block bootstrap, paired when comparing two policies on identical logs.
    rng=np.random.default_rng(seed); rows=block.to_numpy(); idx=rng.integers(0,len(block),(1000,len(block)))
    out=rows[idx].sum(axis=1); cols=list(block.columns)
    def value(b):
        return b[:,cols.index('ips')]/b[:,cols.index('weight')] if method=='snips' else b[:,cols.index(method)]/b[:,cols.index('n')]
    v=value(out)
    if paired is not None:
        assert paired.index.equals(block.index) and list(paired.columns)==cols
        v-=value(paired.to_numpy()[idx].sum(axis=1))
    return np.quantile(v,[.025,.975]).tolist()

def evaluate(d,q,k,mixtures):
    results={}; blocks={}
    for m in mixtures:
        r,b=stats(d,q,k,m)
        r['intervals']={method:interval(b,method) for method in ['ips','snips','dr']}
        results[str(m)]=r;blocks[m]=b
    return results,blocks

def run(raw,output,full):
    output.mkdir(parents=True,exist_ok=True)
    suffix='_full' if full else ''
    paths={p:raw/f'{p}_men{suffix}.csv' for p in ['random','bts']}
    r,b=load(paths['random']),load(paths['bts'])
    items=np.array(sorted(r.item_id.unique()))
    assert set(b.item_id.unique())==set(items)
    assert np.allclose(r.propensity_score,1/len(items))
    train=r[r.day<DAY_TRAIN].reset_index(drop=True)
    val=r[(r.day>=DAY_TRAIN)&(r.day<DAY_TEST)].reset_index(drop=True)
    test=r[r.day>=DAY_TEST].reset_index(drop=True)
    btest=b[b.day>=DAY_TEST].reset_index(drop=True)
    enc,model=fit(train)
    mixtures=[0.,.25,.5,.75,1.]
    vr,vblocks=evaluate(val,predictions(val,items,enc,model),items,mixtures)
    for m in mixtures:
        vr[str(m)]['paired_dr_vs_uniform']=interval(vblocks[m],paired=vblocks[0.])
        vr[str(m)]['paired_ips_vs_uniform']=interval(vblocks[m],'ips',paired=vblocks[0.])
    # Select before test; require positive paired DR and IPS lower endpoints.
    eligible=[m for m in mixtures[1:] if vr[str(m)]['paired_dr_vs_uniform'][0]>0 and vr[str(m)]['paired_ips_vs_uniform'][0]>0]
    chosen=max(eligible,key=lambda m:vr[str(m)]['dr']) if eligible else 0.
    # Also report strongest validation candidate as diagnostic even when gate fails.
    challenger=max(mixtures[1:],key=lambda m:vr[str(m)]['dr'])
    test_mixes=sorted(set([0.,chosen,challenger]))
    rt,rb=evaluate(test,predictions(test,items,enc,model),items,test_mixes)
    bt,bb=evaluate(btest,predictions(btest,items,enc,model),items,test_mixes)
    for result,blocks in [(rt,rb),(bt,bb)]:
        for m in test_mixes:
            result[str(m)]['paired_dr_vs_uniform']=interval(blocks[m],paired=blocks[0.])
            result[str(m)]['paired_ips_vs_uniform']=interval(blocks[m],'ips',paired=blocks[0.])
    # Compare BTS-logged estimates of known uniform policy with independently
    # observed randomized arm, treating on-policy CTR as a noisy reference.
    reference=rt['0.0']['click']
    for method in ['ips','snips','dm','dr','clipped_dr']:
        bt['0.0'][method+'_error_vs_random_ctr']=bt['0.0'][method]-reference
    audit={'items':items.tolist(),'position':1,'train_n':len(train),'train_clicks':int(train.click.sum()),'validation_n':len(val),'test_n_random':len(test),'test_n_bts':len(btest),'train_dates':sorted(train.day.unique().tolist()),'validation_dates':sorted(val.day.unique().tolist()),'test_dates':sorted(test.day.unique().tolist()),'full':full,'inputs':{p:{'name':f.name,'size':f.stat().st_size,'sha256':hashlib.file_digest(f.open('rb'),'sha256').hexdigest()} for p,f in paths.items()}}
    out={'audit':audit,'validation':vr,'selected_mixture':chosen,'diagnostic_challenger':challenger,'test_random':rt,'test_bts':bt}
    (output/'metrics.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({'audit':audit,'selected':chosen,'challenger':challenger,'random':rt,'bts':bt},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sample',action='store_true')
    p.add_argument('--raw',type=Path,default=ROOT/'data/raw/obd')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    run(args.raw,args.output or ROOT/'outputs'/('obd_sample' if args.sample else 'obd_full_men'),not args.sample)
