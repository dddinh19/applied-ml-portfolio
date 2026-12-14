"""Compare a frozen cross-encoder with the validation-selected ESCI ranker.
The decision is made from validation only. A new test report is descriptive.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
import joblib
from sentence_transformers import CrossEncoder
from lab_common import ndcg,stable_top,bootstrap_mean,write_csv,write_json,percentile_ms
from IntentSearch.esci_benchmark import Scorer,BASES,GAINS,predict,DEFAULT,SEED,log

MODEL='cross-encoder/ms-marco-MiniLM-L-6-v2'
WEIGHTS=(0.,.25,.5,.75,1.)

def rrf_blend(a,b,ids,w):
    if w==0:return a
    if w==1:return b
    ranks=[]
    for z in (a,b):
        r=np.empty(len(z),dtype=float);r[stable_top(z,ids,len(z))]=np.arange(1,len(z)+1);ranks.append(r)
    return (1-w)/(60+ranks[0])+w/(60+ranks[1])

def cross_score(cross,s,query,idx):
    return np.asarray(cross.predict([(query,s.d['products'][j]['title']+' '+s.d['products'][j]['brand']+' '+s.d['products'][j]['color']) for j in idx],batch_size=64,show_progress_bar=False)).reshape(-1)

def base_scores(s,models,ranker,q,scores,idx):
    if ranker in models:return predict(models[ranker],ranker,s.features(q,scores,idx))
    if ranker=='hybrid':return s.hybrid(scores,idx)
    return scores[BASES.index(ranker)][idx]

def evaluate(s,cross,groups,saved,output,stage,weights,catalog):
    models=saved['models'];ranker,retrieval,budget=saved['selection'];rows=[];times=[]
    embeds=s.embeddings(groups);allidx=np.arange(len(s.ids));start=time.time()
    for i,(g,p) in enumerate(zip(groups,embeds)):
        q=g['query'];scores=s.scores(q,p);j=np.array([s.map[x] for x in g['labels']]);truth={x:GAINS[l] for x,l in g['labels'].items()}
        exact={x for x,l in g['labels'].items() if l=='E'}
        if catalog:
            ret=s.hybrid(scores,allidx,cutoff=200) if retrieval=='hybrid' else scores[BASES.index(retrieval)]
            pool=stable_top(ret,s.ids,budget)
            union=np.unique(np.concatenate([j,pool]))
        else:pool=None;union=j
        t=time.perf_counter();cross_scores=cross_score(cross,s,q,union);times.append(time.perf_counter()-t)
        c=dict(zip(union,cross_scores))
        for name,idx in [('judged',j),('catalog',pool)]:
            if idx is None:continue
            a=base_scores(s,models,ranker,q,scores,idx);b=np.array([c[x] for x in idx])
            for w in weights:
                z=rrf_blend(a,b,s.ids[idx],w);top=s.ids[idx[stable_top(z,s.ids[idx],10)]].tolist()
                rows.append(dict(query_id=g['id'],task=name,weight=w,ndcg=ndcg(top,truth,10) if name=='judged' and any(truth.values()) else None,
                                 recall10=len(set(top)&exact)/len(exact) if name=='catalog' and exact else None))
        if (i+1)%50==0:log(f'{stage}: {i+1}/{len(groups)} ({time.time()-start:.1f}s)')
    write_csv(output/f'cross_{stage}_per_query.csv',rows)
    summary=[]
    for (task,w) in sorted({(r['task'],r['weight']) for r in rows}):
        rr=[r for r in rows if (r['task'],r['weight'])==(task,w)]
        field='ndcg' if task=='judged' else 'recall10';values=[r[field] for r in rr if r[field] is not None]
        summary.append(dict(task=task,weight=w,mean=float(np.mean(values)),n=len(values)))
    return summary,rows,percentile_ms(times)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT);parser.add_argument('--query');parser.add_argument('--k',type=int,default=10);args=parser.parse_args()
    out=args.output;d=joblib.load(out/'index.joblib');s=Scorer(d,out);saved=joblib.load(out/'rankers.joblib')
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    path=out/'cross_encoder'
    cross=CrossEncoder(str(path) if path.exists() else MODEL,device=device,max_length=128,trust_remote_code=False)
    if not path.exists():cross.save(str(path))
    if args.query:
        selection=json.loads((out/'cross_metrics.json').read_text());w=selection['chosen_weight'];ranker,retr,budget=saved['selection'];ix=np.arange(len(s.ids));scores=s.scores(args.query)
        ret=s.hybrid(scores,ix,200) if retr=='hybrid' else scores[BASES.index(retr)]
        pool=stable_top(ret,s.ids,budget);a=base_scores(s,saved['models'],ranker,args.query,scores,pool)
        z=rrf_blend(a,cross_score(cross,s,args.query,pool),s.ids[pool],w) if w>0 else a
        print(json.dumps([{'product_id':str(s.ids[pool[i]]),'title':d['products'][pool[i]]['title'],'score':float(z[i])} for i in stable_top(z,s.ids[pool],args.k)],indent=2));return
    groups=joblib.load(out/'dataset.joblib')['groups']
    val=[g for g in groups if g['split']=='validation'];test=[g for g in groups if g['split']=='test']
    vs,vr,vt=evaluate(s,cross,val,saved,out,'validation',WEIGHTS,True)
    # Require that adding the expensive cross-encoder not harm validation
    # known-Exact top-10 recall. Primary objective remains judged NDCG.
    baseline_recall=next(r['mean'] for r in vs if r['task']=='catalog' and r['weight']==0.)
    allowed={r['weight'] for r in vs if r['task']=='catalog' and r['mean']>=baseline_recall}
    eligible=[r for r in vs if r['task']=='judged' and r['weight'] in allowed]
    chosen=sorted(eligible,key=lambda r:(-r['mean'],r['weight']))[0]['weight']
    write_json(out/'cross_validation_selection.json',dict(chosen_weight=chosen,validation=vs))
    log(f'Cross-encoder blend selected weight {chosen} on validation; now test')
    ts,tr,tt=evaluate(s,cross,test,saved,out,'test',sorted({0.,1.,chosen}),True)
    b={r['query_id']:r['ndcg'] for r in tr if r['task']=='judged' and r['weight']==0. and r['ndcg'] is not None}
    paired=bootstrap_mean([r['ndcg']-b[r['query_id']] for r in tr if r['task']=='judged' and r['weight']==chosen and r['query_id'] in b],SEED,2000)
    metrics=dict(model=MODEL,device=device,chosen_weight=chosen,validation=vs,test=ts,delta_vs_selected_ranker=paired,
                 cross_batch_latency_validation=vt,cross_batch_latency_test=tt)
    write_json(out/'cross_metrics.json',metrics);log(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
