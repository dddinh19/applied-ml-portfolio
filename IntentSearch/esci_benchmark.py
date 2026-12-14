"""Reproducible real-data study and inference for Amazon ESCI Task 1.

Use original train/test, query-disjoint validation. The catalog is the union of
selected judged products, not the full Amazon catalog. No price data is used.
"""
from __future__ import annotations
import argparse, hashlib, json, re, time, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import joblib
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from lab_common import ndcg, bootstrap_mean, stable_top, write_csv, write_json, file_hash, percentile_ms
from IntentSearch.data import GAINS, tokens
from IntentSearch.model import BM25, SearchIndex

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/raw/esci'
DEFAULT=ROOT/'outputs/esci_v1'
SEED=42
RANKS={'I':0,'C':1,'S':2,'E':3}
FEATURES=['bm25_all','bm25_title','char_cosine','trained_dense','pretrained_cosine',
          'title_coverage','full_coverage','numeric_agreement','title_phrase','title_precision']
BASES=['bm25_all','bm25_title','char','trained_dense','pretrained','hybrid']
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def norm(s): return ' '.join(tokens(s))
def log(s): print(s,flush=True)

def prepare(output, ntrain, nval, ntest):
    cache=output/'dataset.joblib'
    hashes={x:file_hash(DATA/x) for x in ('examples.parquet','products.parquet')}
    key={'hashes':hashes,'counts':[ntrain,nval,ntest],'seed':SEED}
    if cache.exists():
        d=joblib.load(cache)
        if d['key']==key: return d
    examples=pq.read_table(DATA/'examples.parquet',filters=[('small_version','=',1),('product_locale','=','us')]).to_pandas()
    examples['norm']=examples['query'].map(norm)
    examples=examples[examples['norm']!='']
    meta=examples[['query_id','query','norm','split']].drop_duplicates()
    assert not meta['query_id'].duplicated().any()
    test_norm=set(meta.loc[meta.split=='test','norm'])
    meta=meta[(meta.split=='test')|(~meta.norm.isin(test_norm))].copy()
    meta['hash']=meta['norm'].map(lambda s:digest(f'{SEED}:{s}'))
    meta=meta.sort_values(['hash','query_id']).drop_duplicates(['split','norm'])
    pre=meta[meta.split=='train'].copy()
    # Split by normalized query before sampling; training and validation independent.
    isval=pre['hash'].map(lambda h:int(h[:8],16)%5==0)
    subset=pd.concat([pre[~isval].head(ntrain).assign(split='train'),
                      pre[isval].head(nval).assign(split='validation'),
                      meta[meta.split=='test'].head(ntest)])
    assert subset['norm'].is_unique
    grouped=examples[examples.query_id.isin(subset.query_id)].groupby('query_id',sort=False)
    groups=[]
    for row in subset.itertuples():
        g=grouped.get_group(row.query_id)
        if g.groupby('product_id').esci_label.nunique().max()>1: raise ValueError('conflicting judgments')
        labels=dict(zip(g.product_id.astype(str),g.esci_label))
        assert set(labels.values())<=set(GAINS)
        groups.append(dict(id=str(row.query_id),query=row.query,split=row.split,labels=labels))
    ids=sorted({p for g in groups for p in g['labels']})
    wanted=pa.array(ids)
    products=[]
    fields=['product_id','product_locale','product_title','product_description','product_bullet_point','product_brand','product_color']
    for batch in pq.ParquetFile(DATA/'products.parquet').iter_batches(batch_size=32768,columns=fields):
        subset_batch=batch.filter(pc.and_(pc.equal(batch.column(1),'us'),pc.is_in(batch.column(0),value_set=wanted)))
        for r in subset_batch.to_pylist():
            clean=lambda x:re.sub(r'<[^>]+>',' ',str(x or ''))
            title=clean(r['product_title'])
            # Truncate long catalog descriptions to a bounded text budget; full title is preserved.
            text=' '.join([title,clean(r['product_brand']),clean(r['product_color']),clean(r['product_bullet_point'])[:1800],clean(r['product_description'])[:1800]])
            products.append(dict(id=r['product_id'],title=title,text=text,brand=clean(r['product_brand']),color=clean(r['product_color']),price=None,locale='us'))
    products=sorted(products,key=lambda p:p['id'])
    assert len(products)==len(ids) and [p['id'] for p in products]==ids
    counts={s:sum(g['split']==s for g in groups) for s in ['train','validation','test']}
    audit={'source':'amazon-science/esci-data official parquet; Task 1 small_version==1, locale us',
           'scope':'judged union of selected query groups','counts':counts,'products':len(products),
           'judgments':{s:sum(len(g['labels']) for g in groups if g['split']==s) for s in counts},
           'labels':dict(Counter(l for g in groups for l in g['labels'].values()))}
    d=dict(key=key,products=products,groups=groups,audit=audit)
    joblib.dump(d,cache,compress=1);write_json(output/'audit.json',audit)
    write_json(output/'split_manifest.json',{s:[g['id'] for g in groups if g['split']==s] for s in counts})
    log(str(audit));return d

class BoundedEncoder(SearchIndex):
    def encode(self,texts,query=True):
        return np.concatenate([super(BoundedEncoder,self).encode(texts[i:i+256],query) for i in range(0,len(texts),256)]) if len(texts) else np.zeros((0,48),np.float32)

def make_index(products,groups,output,epochs,pretrained):
    cache=output/'index.joblib'
    if cache.exists():
        d=joblib.load(cache)
        if d['epochs']==epochs and d['pretrained_requested']==pretrained and d['ids']==[p['id'] for p in products]: return d
    train=[g for g in groups if g['split']=='train']
    # Reserve disjoint train query groups for the ranker to avoid training on
    # dense similarity scores fitted directly to the same judgments.
    enc=train[:len(train)//2]
    index=BoundedEncoder(products,SEED)
    log(f'Training compact dual encoder on {len(enc)} query groups')
    index.train_dense(enc,dimensions=48,epochs=epochs)
    title_tokens=[tokens(p['title']+' '+p['brand']+' '+p['color']) for p in products]
    char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=150000,sublinear_tf=True,dtype=np.float32)
    log('Building title character TF-IDF index')
    char_docs=char.fit_transform([' '.join(t) for t in title_tokens]).tocsr()
    vectors=None; model_id=None; pretrained_error=None
    if pretrained:
        try:
            from sentence_transformers import SentenceTransformer
            model_id='sentence-transformers/all-MiniLM-L6-v2'
            device='mps' if torch.backends.mps.is_available() else 'cpu'
            log(f'Embedding catalog titles with {model_id} on {device}')
            m=SentenceTransformer(model_id,device=device,trust_remote_code=False)
            m.max_seq_length=96
            m.save(str(output/'pretrained_encoder'))
            vectors=m.encode([p['title']+' '+p['brand']+' '+p['color'] for p in products],batch_size=64,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True).astype(np.float32)
        except Exception as exc:
            pretrained_error=str(exc);model_id=None;log(f'Pretrained encoder unavailable: {exc}; proceeding with trained and lexical methods')
    d=dict(ids=[p['id'] for p in products],products=products,doc_tokens=index.doc_tokens,
           title_tokens=title_tokens,bm25=index.bm25,title_bm25=BM25(title_tokens),
           char=char,char_docs=char_docs,vocab=index.vocab,query_embeddings=index.query_embeddings,
           doc_embeddings=index.document_embeddings,dense_vectors=index.vectors,
           pretrained_vectors=vectors,pretrained_model=model_id,pretrained_error=pretrained_error,
           epochs=epochs,pretrained_requested=pretrained,train_loss=index.losses)
    joblib.dump(d,cache,compress=1);return d

class Scorer:
    def __init__(self,d,output):
        self.d=d;self.ids=np.array(d['ids']);self.map={p:i for i,p in enumerate(self.ids)}
        self.docsets=[set(x) for x in d['doc_tokens']];self.titlesets=[set(x) for x in d['title_tokens']]
        self.titletext=[' '.join(t) for t in d['title_tokens']]
        self.pretrained=None
        if d['pretrained_vectors'] is not None:
            from sentence_transformers import SentenceTransformer
            self.pretrained=SentenceTransformer(str(output/'pretrained_encoder'),device='cpu',trust_remote_code=False)
            self.pretrained.max_seq_length=96
    def scores(self,q,pre=None):
        d=self.d;t=tokens(q);lex=d['bm25'].score(t);title=d['title_bm25'].score(t)
        char=(d['char_docs']@d['char'].transform([norm(q)]).T).toarray().ravel()
        pos=[d['vocab'].get(x,0) for x in t][:96];pos=[x for x in pos if x]
        v=d['query_embeddings'][pos].mean(0) if pos else np.zeros(d['dense_vectors'].shape[1],np.float32)
        dense=d['dense_vectors']@(v/max(np.linalg.norm(v),1e-8))
        p=np.zeros(len(self.ids),np.float32)
        if self.pretrained is not None:
            if pre is None:pre=self.pretrained.encode([q],normalize_embeddings=True,convert_to_numpy=True)[0]
            p=d['pretrained_vectors']@pre
        return [lex,title,char,dense,p]
    def embeddings(self,groups):
        if self.pretrained is None:return [None]*len(groups)
        return self.pretrained.encode([g['query'] for g in groups],batch_size=128,normalize_embeddings=True,show_progress_bar=True)
    def hybrid(self,scores,idx,cutoff=None):
        # Fuse full catalog or supplied judged candidates; ignore zero lexical matches.
        fused=np.zeros(len(idx),np.float32)
        for j in (1,2,4) if self.pretrained else (1,2,3):
            values=scores[j][idx]
            elig=np.flatnonzero(values>0) if j in (1,2) else np.arange(len(idx))
            order=elig[stable_top(values[elig],self.ids[idx][elig],len(elig) if cutoff is None else cutoff)]
            fused[order]+=1/(60+np.arange(1,len(order)+1))
        return fused
    def features(self,q,s,idx):
        qt=set(tokens(q));n=max(1,len(qt)); nums={t for t in qt if any(c.isdigit() for c in t)}
        title_cov=[];body_cov=[];number=[];phrase=[];prec=[]
        for j in idx:
            ts=self.titlesets[j];ds=self.docsets[j];inter=len(qt&ts)
            title_cov.append(inter/n);body_cov.append(len(qt&ds)/n)
            number.append(float(nums<=ds) if nums else 1.)
            phrase.append(float(norm(q) in self.titletext[j]))
            prec.append(inter/max(1,len(ts)))
        return np.column_stack([np.log1p(s[0][idx]),np.log1p(s[1][idx]),s[2][idx],s[3][idx],s[4][idx],
                                title_cov,body_cov,number,phrase,prec]).astype(np.float32)

def train_rankers(X,y,group_sizes):
    scaler=StandardScaler().fit(X);Z=scaler.transform(X)
    ds=[];ys=[];ws=[];at=0
    for n in group_sizes:
        z=Z[at:at+n];g=y[at:at+n];at+=n
        dif=g[:,None]-g[None,:];ii,jj=np.where(dif>0)
        pairs=z[ii]-z[jj];w=np.array([GAINS['ICES'[0]]] if False else [([0,.01,.1,1][g[i]]-[0,.01,.1,1][g[j]]) for i,j in zip(ii,jj)])
        if len(pairs):
            ds.extend([pairs,-pairs]);ys.extend([np.ones(len(pairs)),np.zeros(len(pairs))]);ws.extend([w,w])
    lr=LogisticRegression(C=1.,max_iter=300,random_state=SEED).fit(np.concatenate(ds),np.concatenate(ys),sample_weight=np.concatenate(ws))
    models={'linear':(scaler,lr)}
    try:
        import lightgbm as lgb
        # Integer scaled gains preserve exact ESCI ratios: 0,1,10,100.
        for leaves in (7,15,31):
            m=lgb.LGBMRanker(objective='lambdarank',label_gain=[0,1,10,100],metric='ndcg',n_estimators=120,
                             learning_rate=.05,num_leaves=leaves,min_child_samples=30,reg_lambda=2.,random_state=SEED,
                             n_jobs=4,verbosity=-1)
            m.fit(X,y,group=group_sizes);models[f'lambdamart_{leaves}']=m
    except Exception as exc:
        log(f'LambdaMART unavailable: {exc}')
        from sklearn.ensemble import HistGradientBoostingRegressor
        for leaves in (7,15,31):
            m=HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=leaves,l2_regularization=2.,random_state=SEED)
            m.fit(X,np.array([0,.01,.1,1])[y]);models[f'gain_tree_{leaves}']=m
    return models

def predict(model,name,X):
    if name=='linear':
        scale,lr=model;return lr.decision_function(scale.transform(X))
    if name.startswith('lambdamart'):return model.booster_.predict(X)
    return model.predict(X)

def evaluate(scorer,groups,models,output,stage,selection=None):
    rows=[];timings=[];budgets=(20,50,100,200)
    query_vectors=scorer.embeddings(groups)
    all_ids=np.arange(len(scorer.ids))
    start=time.time()
    for i,(g,p) in enumerate(zip(groups,query_vectors)):
        t=time.perf_counter();s=scorer.scores(g['query'],p)
        ids=list(g['labels']);j=np.array([scorer.map[x] for x in ids]);truth={p:GAINS[l] for p,l in g['labels'].items()}
        exact={p for p,l in g['labels'].items() if l=='E'}
        X=scorer.features(g['query'],s,j)
        methods={n:s[k][j] for k,n in enumerate(BASES[:5]) if n!='pretrained' or scorer.pretrained is not None}
        methods['hybrid']=scorer.hybrid(s,j)
        for n,m in models.items():methods[n]=predict(m,n,X)
        for n,z in methods.items():
            ranking=scorer.ids[j[stable_top(z,scorer.ids[j],10)]].tolist()
            rows.append(dict(query_id=g['id'],query=g['query'],method=n,task='judged',budget=0,
                             ndcg=ndcg(ranking,truth,10),has_gain=int(any(truth.values())),has_exact=int(bool(exact)),recall=None,recall10=None,judged_fraction=None))
        # Candidate retrieval is a distinct known-positive task.
        all_scores={n:s[k] for k,n in enumerate(BASES[:5]) if n!='pretrained' or scorer.pretrained is not None}
        all_scores['hybrid']=scorer.hybrid(s,all_ids,cutoff=200)
        for n,score in all_scores.items():
            order=stable_top(score,scorer.ids,200)
            for b in budgets:
                pool=scorer.ids[order[:b]].tolist()
                top=pool[:10]
                rows.append(dict(query_id=g['id'],query=g['query'],method=n,task='catalog',budget=b,
                                 ndcg=None,has_gain=int(any(truth.values())),has_exact=int(bool(exact)),
                                 recall=len(exact.intersection(pool))/len(exact) if exact else None,
                                 recall10=len(exact.intersection(top))/len(exact) if exact else None,
                                 judged_fraction=len(set(top)&set(truth))/len(top)))
        if selection:
            name,ret,budget=selection
            pool=stable_top(all_scores[ret],scorer.ids,budget)
            xx=scorer.features(g['query'],s,pool)
            if name in models: scores=predict(models[name],name,xx)
            elif name=='hybrid':scores=all_scores['hybrid'][pool]
            else:scores=all_scores[name][pool]
            top=scorer.ids[pool[stable_top(scores,scorer.ids[pool],10)]].tolist()
            candidates=scorer.ids[pool].tolist()
            rows.append(dict(query_id=g['id'],query=g['query'],method='selected_pipeline',task='catalog',budget=budget,
                            ndcg=None,has_gain=int(any(truth.values())),has_exact=int(bool(exact)),recall=len(exact.intersection(candidates))/len(exact) if exact else None,
                            recall10=len(exact.intersection(top))/len(exact) if exact else None,judged_fraction=len(set(top)&set(truth))/len(top)))
        timings.append(time.perf_counter()-t)
        if (i+1)%50==0:log(f'{stage}: {i+1}/{len(groups)} queries ({time.time()-start:.1f}s)')
    write_csv(output/f'{stage}_per_query.csv',rows)
    summary=[]
    for n,task,b in sorted({(r['method'],r['task'],r['budget']) for r in rows}):
        rr=[r for r in rows if (r['method'],r['task'],r['budget'])==(n,task,b)]
        def mean(f,flag=None):
            v=[r[f] for r in rr if r[f] is not None and (flag is None or r[flag])]
            return float(np.mean(v)) if len(v) else None
        summary.append(dict(method=n,task=task,budget=b,n=len(rr),ndcg=mean('ndcg','has_gain'),candidate_recall=mean('recall'),
                            recall10=mean('recall10'),judged_fraction=mean('judged_fraction'),no_gain=sum(not r['has_gain'] for r in rr),no_exact=sum(not r['has_exact'] for r in rr)))
    return summary,rows,percentile_ms(timings)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--output',type=Path,default=DEFAULT);a.add_argument('--train',type=int,default=1200)
    a.add_argument('--validation',type=int,default=300);a.add_argument('--test',type=int,default=500)
    a.add_argument('--epochs',type=int,default=12);a.add_argument('--no-pretrained',action='store_true')
    a.add_argument('--query');a.add_argument('--k',type=int,default=10)
    args=a.parse_args();out=args.output
    if args.query:
        d=joblib.load(out/'index.joblib');s=Scorer(d,out);saved=joblib.load(out/'rankers.joblib')
        name,retr,budget=saved['selection'];models=saved['models'];scores=s.scores(args.query);ix=np.arange(len(s.ids))
        all_scores={n:scores[k] for k,n in enumerate(BASES[:5])};all_scores['hybrid']=s.hybrid(scores,ix,200)
        pool=stable_top(all_scores[retr],s.ids,budget)
        z=predict(models[name],name,s.features(args.query,scores,pool)) if name in models else all_scores[name][pool]
        order=stable_top(z,s.ids[pool],args.k)
        print(json.dumps([{'product_id':str(s.ids[pool[i]]),'title':d['products'][pool[i]]['title'],'score':float(z[i])} for i in order],indent=2));return
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    dataset=prepare(out,args.train,args.validation,args.test);groups=dataset['groups']
    d=make_index(dataset['products'],groups,out,args.epochs,not args.no_pretrained);s=Scorer(d,out)
    train=[g for g in groups if g['split']=='train'];ranktrain=train[len(train)//2:]
    log(f'Building ranker features on {len(ranktrain)} held-back training query groups')
    vectors=s.embeddings(ranktrain);Xs=[];ys=[];sizes=[]
    for i,(g,p) in enumerate(zip(ranktrain,vectors)):
        idx=np.array([s.map[x] for x in g['labels']]);Xs.append(s.features(g['query'],s.scores(g['query'],p),idx))
        ys.extend([RANKS[l] for l in g['labels'].values()]);sizes.append(len(idx))
        if (i+1)%100==0:log(f'Ranker features: {i+1}/{len(ranktrain)}')
    models=train_rankers(np.concatenate(Xs),np.array(ys),sizes)
    val=[g for g in groups if g['split']=='validation'];test=[g for g in groups if g['split']=='test']
    vs,vr,vt=evaluate(s,val,models,out,'validation')
    # Select judged ranker by held-out query NDCG; choose retrieval based on known
    # Exact recall at an affordable fixed max candidate pool. No test-driven selection.
    best=max((r for r in vs if r['task']=='judged'),key=lambda r:r['ndcg'])['method']
    frontier=[r for r in vs if r['task']=='catalog']
    maxrec=max(r['candidate_recall'] for r in frontier)
    eligible=[r for r in frontier if r['candidate_recall']>=.95*maxrec]
    chosen=sorted(eligible,key=lambda r:(r['budget'],-r['candidate_recall'],-r['recall10'],r['method']))[0]
    selection=[best,chosen['method'],chosen['budget']]
    log(f'Validation selected {selection}')
    joblib.dump(dict(models=models,selection=selection),out/'rankers.joblib',compress=1)
    write_json(out/'validation_selection.json',dict(selection=selection,validation=vs))
    ts,tr,tt=evaluate(s,test,models,out,'test',selection)
    baseline={r['query_id']:r['ndcg'] for r in tr if r['method']=='bm25_all' and r['task']=='judged' and r['has_gain']}
    paired={n:bootstrap_mean([r['ndcg']-baseline[r['query_id']] for r in tr if r['task']=='judged' and r['method']==n and r['query_id'] in baseline],SEED,2000) for n in {r['method'] for r in tr if r['task']=='judged'}}
    metrics=dict(audit=dataset['audit'],input_sha256=dataset['key']['hashes'],source_sha256=file_hash(Path(__file__)),
                 seed=SEED,selection=selection,features=FEATURES,epochs=args.epochs,validation=vs,test=ts,
                 paired_ndcg_delta_vs_bm25=paired,pretrained_model=d['pretrained_model'],pretrained_error=d['pretrained_error'],
                 train_dense_loss=d['train_loss'],evaluation_latency_all_methods=tt)
    write_json(out/'metrics.json',metrics)
    lines=['# IntentSearch real ESCI evaluation','','Official Amazon Shopping Queries Task 1, US English. Query-level splits; bounded sample and judged-product union catalog. NDCG@10 uses direct ESCI gains 1, .1, .01, 0; excludes zero-gain queries.','',str(dataset['audit']),'',f'Frozen validation choice: **{selection}**.','',
           '| Method | Validation judged NDCG@10 | Test judged NDCG@10 | Paired improvement vs BM25 (95% interval) |','|---|---:|---:|---|']
    for r in sorted([x for x in ts if x['task']=='judged'],key=lambda r:-r['ndcg']):
        v=next(x for x in vs if x['task']=='judged' and x['method']==r['method']);ci=paired[r['method']]
        lines.append(f"| {r['method']} | {v['ndcg']:.4f} | {r['ndcg']:.4f} | {ci['mean']:+.4f} [{ci['low']:+.4f}, {ci['high']:+.4f}] |")
    lines+=['','## Catalog retrieval (known Exact products, not exhaustive ground truth)','','| Method | Budget | Candidate recall | Recall@10 | Judged fraction@10 |','|---|---:|---:|---:|---:|']
    for r in ts:
        if r['task']=='catalog' and (r['budget']==selection[2] or r['method']=='selected_pipeline'):
            lines.append(f"| {r['method']} | {r['budget']} | {r['candidate_recall']:.4f} | {r['recall10']:.4f} | {r['judged_fraction']:.4f} |")
    lines+=['','No price fields in ESCI; no price-filter or production claims. Unjudged catalog products stay unknown. Train/validation/test judgments are disjoint by normalized query. The compact encoder and ranker train on disjoint halves of training. Pretrained model is a frozen external representation; possible pretraining overlap cannot be ruled out. Test evaluated after freezing selection. See metrics.json, split_manifest.json, and per-query CSVs.','']
    (out/'REPORT.md').write_text('\n'.join(lines))
    log('\n'.join(lines))
if __name__=='__main__':main()
