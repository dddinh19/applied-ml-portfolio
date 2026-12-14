from __future__ import annotations
import time
import numpy as np
from lab_common import bootstrap_mean,manifest,ndcg,percentile_ms,recall,render_table,write_csv,write_json
from .data import GAINS,load_esci,tokens
from .model import SearchIndex


def query_type(query):
    if any(any(c.isdigit() for c in token) for token in tokens(query)):return 'model_number'
    if any(t in tokens(query) for t in ('under','below')):return 'price_constraint'
    return 'descriptive'


def evaluate(index,groups,method,k=10,budget=40):
    rows=[];timings=[]
    for group in groups:
        truth={p:GAINS[label] for p,label in group['labels'].items()}
        exact={p for p,label in group['labels'].items() if label=='E'}
        start=time.perf_counter();full=index.search(group['query'],k,method,budget)
        timings.append(time.perf_counter()-start)
        # Judged-set evaluation intentionally scores every judged document before top-k.
        judged=index.search(group['query'],k,method,max(k,len(truth)),allowed_ids=set(truth))
        ranking=[r['product_id'] for r in full['results']];pool=full['candidate_ids']
        judged_rank=[r['product_id'] for r in judged['results']]
        rows.append({'query_id':group['id'],'query':group['query'],'slice':query_type(group['query']),
                     'method':method,'budget':budget,'has_gain':int(any(truth.values())),
                     'judged_ndcg':ndcg(judged_rank,truth,k),
                     'has_exact':int(bool(exact)),
                     'known_exact_recall_at_k':recall(ranking,exact,k),
                     'known_exact_candidate_recall':recall(pool,exact,len(pool)),
                     'judged_fraction_at_k':len(set(ranking)&set(truth))/max(len(ranking),1),
                     'retrieval_misses':len(exact-set(pool)),
                     'ranking_misses':len((exact&set(pool))-set(ranking)),
                     'top_results':'|'.join(ranking)})
    if not rows:raise ValueError('Empty query evaluation set')
    def mean(field,flag=None):
        values=[r[field] for r in rows if flag is None or r[flag]]
        return float(np.mean(values)) if values else None
    summary={'method':method,'budget':budget,'queries':len(rows),
             'judged_ndcg':mean('judged_ndcg','has_gain'),
             'known_exact_recall_at_k':mean('known_exact_recall_at_k','has_exact'),
             'known_exact_candidate_recall':mean('known_exact_candidate_recall','has_exact'),
             'judged_fraction_at_k':mean('judged_fraction_at_k'),
             'queries_without_gain':sum(not r['has_gain'] for r in rows),
             'queries_without_exact':sum(not r['has_exact'] for r in rows),
             'ndcg_ci95':bootstrap_mean([r['judged_ndcg'] for r in rows if r['has_gain']]),
             'latency':percentile_ms(timings),
             'slices':{s:{'queries':sum(r['slice']==s for r in rows),
                         'judged_ndcg':float(np.mean([r['judged_ndcg'] for r in rows if r['slice']==s]))}
                       for s in sorted(set(r['slice'] for r in rows))}}
    return summary,rows


def run(products_path,examples_path,output,config):
    output.mkdir(parents=True,exist_ok=True)
    products,groups,audit=load_esci(products_path,examples_path,config.get('locale','us'),config.get('max_queries'))
    train=[g for g in groups if g['split']=='train'];val=[g for g in groups if g['split']=='validation']
    test=[g for g in groups if g['split']=='test']
    start=time.perf_counter()
    print('IntentSearch: training dense query/document towers on training queries',flush=True)
    index=SearchIndex(products,config['seed']).train_dense(train,config.get('dimensions',48),config.get('epochs',30))
    print('IntentSearch: training pairwise relevance ranker',flush=True)
    index.fit_ranker(train)
    training_seconds=time.perf_counter()-start
    k=config.get('k',10);frontier=[]
    for budget in sorted(set([max(k,10),max(k,20),max(k,40),max(k,80)])):
        score,_=evaluate(index,val,'rerank',k,budget);frontier.append(score)
    known=[s for s in frontier if s['known_exact_candidate_recall'] is not None]
    if not known:raise ValueError('Validation requires some Exact judgments for budget selection')
    maximum=max(s['known_exact_candidate_recall'] for s in known)
    budget=min(s['budget'] for s in known if s['known_exact_candidate_recall']>=.95*maximum)
    scores=[];rows=[]
    for method in ('bm25','dense','hybrid','rerank'):
        summary,detail=evaluate(index,test,method,k,budget);scores.append(summary);rows.extend(detail)
    metadata={'data_kind':config['data_kind'],'encoder':'supervised mean-token dual encoder trained from scratch',
              'locale':config.get('locale','us'),'budget':budget,'catalog_size':len(products),
              'gain_mapping':GAINS,'corpus_scope':audit['corpus_scope']}
    index.save(output/'model',metadata)
    cold=time.perf_counter();restored=SearchIndex.load(output/'model');load_seconds=time.perf_counter()-cold
    query=test[0]['query']
    if index.search(query)['results']!=restored.search(query)['results']:
        raise RuntimeError('Search artifact reload changes ranking')
    model_bytes=sum(p.stat().st_size for p in (output/'model').glob('*'))
    baseline={r['query_id']:r['judged_ndcg'] for r in rows if r['method']=='bm25' and r['has_gain']}
    paired={method:bootstrap_mean([r['judged_ndcg']-baseline[r['query_id']] for r in rows
                                   if r['method']==method and r['query_id'] in baseline],config['seed'])
            for method in ('bm25','dense','hybrid','rerank')}
    metrics={'data_kind':config['data_kind'],'audit':audit,'config':config,'paired_ndcg_delta_vs_bm25':paired,'selected_budget':budget,
             'validation_budget_frontier':frontier,'test':scores,'dense_loss':index.losses,
             'ranker':index.ranker_info,'training_seconds':training_seconds,
             'artifact_load_ms':load_seconds*1000,'artifact_bytes':model_bytes,
             'dense_array_bytes':index.vectors.nbytes,'vocabulary':len(index.vocab)}
    write_json(output/'metrics.json',metrics)
    write_json(output/'manifest.json',manifest('IntentSearch',[products_path,examples_path],config,config['data_kind']))
    write_json(output/'split_manifest.json',{s:[g['id'] for g in groups if g['split']==s] for s in ('train','validation','test')})
    write_csv(output/'per_query.csv',rows)
    table=render_table(scores,['method','judged_ndcg','known_exact_recall_at_k','known_exact_candidate_recall','judged_fraction_at_k'])
    report=f'''# IntentSearch — experiment report

Data: **{config['data_kind']}**; corpus: **{audit['corpus_scope']}**. No Amazon benchmark claim is made for synthetic data.

## Held-out queries (K={k}, candidate budget={budget})

{table}

Judged NDCG ranks only the products labeled for each query. Catalog recall counts known Exact products; unjudged products remain unknown.
These are separate tasks. A low judged fraction is not evidence that all other retrieved products are irrelevant.
Queries without positive gains or Exact labels are counted separately and excluded from the corresponding undefined aggregate metric.

## Implementation and selection

BM25 uses an inverted index. Dense retrieval uses a supervised mean-token dual encoder, trained from scratch on training judgments only.
It is not a downloaded pretrained sentence transformer. Hybrid search uses reciprocal rank fusion. The reranker is a trained linear pairwise RankNet model with ideal-discount gain weights, not LambdaMART.
The smallest validation budget retaining at least 95% of the highest known-Exact candidate recall was selected, then test queries were evaluated.
Training/query split IDs, query-level misses, model-number slices, and the complete validation frontier are saved alongside this report.

## Efficiency and operations

Training took {training_seconds:.2f} seconds; artifact load took {load_seconds*1000:.2f} ms; saved artifacts occupy {model_bytes} bytes.
Warm p50/p95 CPU latency is measured by method in `metrics.json`. The current dense index uses exact scanning; this is a local baseline, not an ANN scaling result.
To update catalog text or judgments, rerun training into a new output directory and start the server with that model path. Artifacts include schema/version metadata and reload checks.
Price filtering uses structured prices only; unknown prices are excluded when a price ceiling is requested.

## Limitations

The synthetic task has constructed product families and is useful for integration checks, not evidence of production semantic relevance.
For real ESCI, supply CSV exports or a compatible optional PyArrow for Parquet; preserve locale joins and official test queries.
The optional generative RAG extension is outside the core implementation. Search results expose product identifiers as evidence references.
'''
    (output/'REPORT.md').write_text(report)
    return metrics
