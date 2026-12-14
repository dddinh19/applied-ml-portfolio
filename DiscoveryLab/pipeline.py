from __future__ import annotations
from collections import defaultdict
import time
import numpy as np
from lab_common import bootstrap_mean, manifest, ndcg, percentile_ms, recall, render_table, write_csv, write_json
from .data import load_movies, load_ratings, split
from .model import Recommender, train_ranker


def evaluate(model, future, method, k=10, discovery=0., candidates=80):
    targets=defaultdict(set); raw_users=set(); all_positive=0; unavailable=0; watched=0
    for u,i,r,_ in future:
        u,i=int(u),int(i);raw_users.add(u)
        if r>=4:
            all_positive+=1
            if i not in model.item_map: unavailable+=1
            elif i in model.seen.get(u,set()): watched+=1
            else: targets[u].add(i)
    rows=[]; catalog=set(); timings=[]
    for u in sorted(targets):
        t=time.perf_counter()
        results,pool=model.recommend(u,k,method,discovery,candidates=candidates)
        timings.append(time.perf_counter()-t)
        ranked=[r['movieId'] for r in results];catalog.update(ranked)
        ix=[model.item_map[i] for i in ranked]
        similarity=model.genre[ix] @ model.genre[ix].T
        n=len(ix)
        diversity=float(1-(similarity.sum()-np.trace(similarity))/(n*(n-1))) if n>1 else 0.
        novelty=float(np.mean(-np.log2((model.counts[ix]+1)/(model.counts.sum()+len(model.ids))))) if n else 0.
        rows.append({'user_id':u,'history_size':len(model.seen.get(u,set())),
                     'slice':'cold' if u not in model.user_map else ('short' if len(model.seen[u])<20 else 'long'),
                     'target_count':len(targets[u]), 'recall':recall(ranked,targets[u],k),
                     'ndcg':ndcg(ranked,{i:1 for i in targets[u]},k),
                     'candidate_recall':recall(pool,targets[u],len(pool)),
                     'diversity':diversity,'novelty_bits':novelty,
                     'recommendations':'|'.join(map(str,ranked))})
    if not rows: raise ValueError('No users have eligible future positives')
    summary={metric:float(np.mean([r[metric] for r in rows])) for metric in
             ('recall','ndcg','candidate_recall','diversity','novelty_bits')}
    summary.update({'method':method,'discovery':discovery,'users':len(rows),
                    'coverage':len(catalog)/len(model.ids),'ndcg_ci95':bootstrap_mean([r['ndcg'] for r in rows]),
                    'latency':percentile_ms(timings),
                    'population':{'future_users':len(raw_users),'eligible_users':len(rows),
                                  'users_without_eligible_positives':len(raw_users)-len(rows),
                                  'positive_events':all_positive,'unavailable_positive_events':unavailable,
                                  'watched_positive_events':watched},
                    'slices':{s:{'users':sum(r['slice']==s for r in rows),
                                 'ndcg':float(np.mean([r['ndcg'] for r in rows if r['slice']==s]))}
                              for s in ('cold','short','long') if any(r['slice']==s for r in rows)}})
    return summary,rows


def run(ratings_path,movies_path,output,config):
    output.mkdir(parents=True,exist_ok=True)
    movies=load_movies(movies_path);ratings=load_ratings(ratings_path,movies,config.get('max_users'),config.get('seed',42))
    a,b,c=(config[x] for x in ('train_end','validation_end','test_end'))
    if not a<b<c: raise ValueError('Require train_end < validation_end < test_end')
    train,validation=split(ratings,a,b)
    final_history,test=split(ratings,b,c)
    inner_cutoff=float(np.quantile(train[:,3],.78))
    inner_history,inner_future=split(train,inner_cutoff,a)
    dim=config.get('dimensions',24);epochs=config.get('epochs',24);seed=config.get('seed',42)
    print('DiscoveryLab: training inner temporal ranker features',flush=True)
    inner=Recommender(movies,inner_history,seed).fit(dim,epochs)
    weights,ranker_info=train_ranker(inner,inner_future,seed)
    print('DiscoveryLab: comparing BPR and pointwise BCE on validation',flush=True)
    models={};objective_results=[]
    for objective in ('bpr','bce'):
        model=Recommender(movies,train,seed).fit(dim,epochs,objective)
        model.ranker=weights
        summary,_=evaluate(model,validation,'mf',config['k'],candidates=config['candidates'])
        objective_results.append({'objective':objective,'ndcg':summary['ndcg'],'recall':summary['recall'],
                                  'loss_curve':model.losses})
        models[objective]=model
    chosen=max(objective_results,key=lambda r:r['ndcg'])['objective']
    model=models[chosen]; frontier=[]
    for amount in (0.,.15,.3,.5):
        summary,_=evaluate(model,validation,'pipeline',config['k'],amount,config['candidates'])
        frontier.append(summary)
    minimum=frontier[0]['ndcg']*.95
    selected=max((r for r in frontier if r['ndcg']>=minimum),key=lambda r:(r['diversity'],r['coverage']))
    discovery=selected['discovery']
    print(f'DiscoveryLab: refitting {chosen}; held-out test evaluation',flush=True)
    final=Recommender(movies,final_history,seed).fit(dim,epochs,chosen); final.ranker=weights
    scores=[];all_rows=[]
    for method,amount in [('popularity',0.),('content',0.),('mf',0.),('pipeline',0.),('pipeline',discovery)]:
        label=method if amount==0 else f'pipeline_discovery_{amount}'
        if any(r['label']==label for r in scores): continue
        summary,rows=evaluate(final,test,method,config['k'],amount,config['candidates'])
        summary['label']=label;scores.append(summary)
        all_rows.extend(dict(row,method=label) for row in rows)
    artifact_manifest=manifest('DiscoveryLab',[ratings_path,movies_path],config,config['data_kind'])
    final.save(output/'model',{'data_kind':config['data_kind'],'cutoff':b,'objective':chosen,
                              'discovery':discovery,'catalog_size':len(final.ids),'seed':seed,
                              'candidates':config['candidates'],'k':config['k'],
                              'training_input_sha256':artifact_manifest['input_sha256']})
    restored=Recommender.load(output/'model')
    probe=int(final.users[0])
    if restored.recommend(probe)[0]!=final.recommend(probe)[0]:
        raise RuntimeError('Saved recommendation model differs after reload')
    paired={}
    baseline={r['user_id']:r['ndcg'] for r in all_rows if r['method']=='popularity'}
    for label in {r['method'] for r in all_rows}:
        paired[label]=bootstrap_mean([r['ndcg']-baseline[r['user_id']] for r in all_rows if r['method']==label],seed)
    report={'data_kind':config['data_kind'],'config':config,'paired_ndcg_delta_vs_popularity':paired,'selected_objective':chosen,
            'selected_discovery':discovery,'ranker':ranker_info,'ranker_train_end':a,
            'inner_feature_cutoff':inner_cutoff,'objective_validation':objective_results,
            'diversity_validation':frontier,'test':scores,'final_training_loss':final.losses}
    write_json(output/'metrics.json',report);write_json(output/'manifest.json',artifact_manifest)
    write_csv(output/'per_user.csv',all_rows)
    table=render_table(scores,['label','recall','ndcg','candidate_recall','coverage','diversity'])
    text=f'''# DiscoveryLab — experiment report

Data: **{config['data_kind']}**. All numbers below were computed by this run.
The synthetic run validates implementation and behavior; it is not evidence of MovieLens quality or business uplift.

## Held-out temporal test (K={config['k']})

{table}

Training ends at {a}; validation ends at {b}; test ends at {c} (Unix UTC seconds).
The ranker uses an inner training-period temporal holdout. BPR/BCE and diversity are selected on validation only.
The final retriever is refit through validation, with the already trained ranker, before testing.
Chosen objective: **{chosen}**. Chosen discovery gain: **{discovery}** (maximum validation diversity while retaining at least 95% of no-diversity NDCG).

## Interpretation and limitations

Compare popularity, metadata content, MF, and the two-stage pipeline in the table; a more complicated model is not automatically better.
Candidate recall measures the retrieval ceiling. Per-user results, history-length slices, bootstrap intervals, loss curves, and measured CPU latency are in `metrics.json` and `per_user.csv`.
The ranker learns future positive interactions versus unobserved proxy negatives; this is not an exposure-aware click model.
Catalog eligibility is approximated by historical observation. Future-only items are counted as unavailable; cold users use metadata/popularity fallback.
The exact vector scan is intended for a single-machine baseline. It is not an ANN or distributed deployment.

## Reproduce

Use the configuration and input hashes in `manifest.json`. Model arrays are stored without pickle in `model/` and checked after reload.
Use `python -m DiscoveryLab.main run --help` for real MovieLens CSVs and explicit temporal boundaries.
'''
    (output/'REPORT.md').write_text(text)
    return report
