"""Run with python -m DiscoveryLab.rolling_experiment --output <new-directory>."""
import argparse
import csv
from collections import defaultdict
import gzip
from pathlib import Path

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from lab_common import file_hash, manifest, ndcg, read_json, write_csv, write_json
from .data import load_movies, load_ratings
from .model import Recommender
from .pipeline import evaluate
from .rolling_models import (DIAGNOSTICS, FEATURE_SUBSETS, POPULAR, RANKERS, Snapshot, historical_rankers,
                             targets_for, top)

HERE = Path(__file__).resolve().parent
ROLLING = (.4, .5, .6, .7, .8)
PERSONAL = ('bpr', 'bpr_low', 'ease50', 'ease200', 'bpr_recent365_0.25',
            'bpr_recent365_0.5', 'bpr_decay365_0.25', 'bpr_decay365_0.5',
            'low_decay365_0.5', 'ease200_decay365_0.5', *RANKERS)


def archived_baseline(movies, ratings, name):
    folder = HERE/'outputs'/name
    cfg = read_json(folder/'manifest.json')['config']
    start, end = cfg['validation_end'], cfg['test_end']
    history = ratings[ratings[:, 3] < start]
    future = ratings[(ratings[:, 3] >= start) & (ratings[:, 3] < end)]
    m = Recommender(movies, history)
    targets = targets_for(m, future)
    with (folder/'per_user.csv').open() as stream:
        ref = {int(r['user_id']):r for r in csv.DictReader(stream) if r['method']=='popularity'}
    assert set(ref) == set(targets)
    for u, likes in targets.items():
        eligible = np.flatnonzero(~np.isin(m.ids, list(m.seen.get(u, ()))))
        ids = m.ids[top(eligible, m.counts, m.ids, 10)]
        assert list(ids) == list(map(int, ref[u]['recommendations'].split('|')))
        assert abs(ndcg(ids, dict.fromkeys(likes, 1), 10) - float(ref[u]['ndcg'])) < 1e-10
    return dict(start=start, end=end, users=len(ref), ndcg=np.mean([float(r['ndcg']) for r in ref.values()]))


def score_window(movies, ratings, start, end, name, archived=None, serve_dir=None):
    print(f'{name}: fitting on timestamps < {start}', flush=True)
    hist = ratings[ratings[:, 3] < start]
    future = ratings[(ratings[:, 3] >= start) & (ratings[:, 3] < end)]
    rankers, audit = historical_rankers(movies, hist, start)
    snap = Snapshot(movies, hist, start)
    m = snap.model
    targets = targets_for(m, future)
    rows, pools, expected = [], [], {}
    if archived:
        with np.load(HERE/'outputs'/archived/'model/embeddings.npz') as z:
            w = z['ranker'].copy()
    for u, truth in sorted(targets.items()):
        eligible, old, new, scores, x = snap.for_user(u)
        positives = dict.fromkeys(truth, 1)
        if x is not None:
            for kind, ranker in rankers.items():
                feats = x[:, FEATURE_SUBSETS[kind]] if kind in FEATURE_SUBSETS else x
                scores[kind] = ranker.decision_function(feats)
            if archived:
                scores['legacy'] = x[:, :4] @ w[:4] + w[4] + x[:, 4]*w[5]
        cohort = 'returning' if u in m.user_map else 'new'
        if serve_dir is not None:
            selected = scores.get('candidate_ranker', scores['decay365'])
            expected[u] = m.ids[top(eligible, selected, m.ids, 10)].tolist()
        for protocol, subset in [('full', eligible), ('original100', old), ('trend100', new)]:
            hits = len(set(m.ids[subset]) & truth)
            discounts = 1 / np.log2(np.arange(2, 12))
            oracle = discounts[:min(10, hits)].sum()/discounts[:min(10, len(truth))].sum()
            pools.append((name,u,cohort,protocol,len(subset),len(truth),hits,hits/len(truth),oracle))
            row = dict(window=name,user=u,cohort=cohort,pool=protocol)
            for method, score in scores.items():
                ranked = m.ids[top(subset, score, m.ids, 10)]
                row[method] = ndcg(ranked,positives,10)
            rows.append(row)
    audit.update(start=start,end=end,history_events=len(hist),future_events=len(future),
                 active=int(len(np.unique(future[:, 0]))),eligible=len(targets),
                 catalog=len(m.ids), with_likes=sum(bool(m.likes.get(u)) for u in targets))
    if serve_dir is not None:
        ranker = rankers['candidate_ranker']
        m.candidate_weights = ranker.coef_[0]
        m.candidate_intercept = float(ranker.intercept_[0])
        m.decayed_counts = snap.counts['decay365']
        m.ease_scores = snap.ease[200]
        metadata = dict(data_kind='user_supplied_movielens',cutoff=start,seed=42,k=10,
                        policy='candidate_ranker',fallback='decay365',candidates=len(m.ids),
                        discovery=0,objective='bpr',catalog_size=len(m.ids))
        m.save(serve_dir/'model',metadata)
        restored = Recommender.load(serve_dir/'model')
        for user, ids in expected.items():
            result,_ = restored.recommend(user)
            assert [r['movieId'] for r in result]==ids,(name,user,'serving parity')
        test=[]
        for method in ('popularity','decayed_popularity','pipeline'):
            summary,_ = evaluate(restored,future,method,candidates=100)
            test.append(dict(summary,label=method))
        write_json(serve_dir/'metrics.json',dict(data_kind=metadata['data_kind'],test=test,
                   config=metadata,period='previously seen 80/10/10 replay'))
        audit['verified_served_top_tens'] = len(expected)
    keys = ['window','user','cohort','pool','size','targets','hits','recall','oracle']
    return rows, [dict(zip(keys,r)) for r in pools], audit


def intervals(values, users):
    # Each draw samples user IDs; rows for the same person travel together across time.
    unique, idx = np.unique(users, return_inverse=True)
    totals = np.bincount(idx, weights=values)
    sizes = np.bincount(idx)
    picks = np.random.default_rng(42).integers(len(unique), size=(3000,len(unique)))
    draws = totals[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return np.quantile(draws, [.025,.975])


def group(rows, *keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def column(rows, field):
    return np.array([r[field] for r in rows])


def apply_fallback(rows, fallback):
    for r in rows:
        for name in (*PERSONAL, *DIAGNOSTICS):
            r.setdefault(name,r[fallback])
        if r['window'].startswith('seen'):
            r.setdefault('legacy',r['all_time'])


def supported(rows, challenger, comparator):
    delta = column(rows,challenger)-column(rows,comparator)
    lower,upper = intervals(delta,column(rows,'user'))
    wins = sum((column(rs,challenger)-column(rs,comparator)).mean()>1e-12
               for rs in group(rows,'window').values())
    return dict(delta=float(delta.mean()),low=float(lower),high=float(upper),
                wins=int(wins),supported=bool(lower>0 and wins>=3))


def choose(rows):
    full = [r for r in rows if r['pool']=='full']
    best_pop = max(POPULAR,key=lambda k:column(full,k).mean())
    pop_check = supported(full,best_pop,'all_time')
    fallback = best_pop if pop_check['supported'] else 'all_time'
    apply_fallback(rows,fallback)
    warm = [r for r in full if r['cohort']=='returning']
    nominee = max(PERSONAL,key=lambda k:column(warm,k).mean())
    check = supported(warm,nominee,fallback)
    adopt = check['supported'] and column(full,nominee).mean()>=column(full,fallback).mean()
    return dict(popularity_nominee=best_pop,popularity_evidence=pop_check,
                fallback=fallback,personal_nominee=nominee,personal_evidence=check,
                choice=nominee if adopt else fallback)


def summarize(rows, fallback, period):
    stats = []
    for (pool,),rs in group(rows,'pool').items():
        for (cohort,),sub in [(('all',),rs), *group(rs,'cohort').items()]:
            methods = [*POPULAR,*PERSONAL,*DIAGNOSTICS]
            if 'legacy' in sub[0]: methods.append('legacy')
            users = column(sub,'user')
            for method in methods:
                values=column(sub,method)
                d=values-column(sub,fallback)
                da=values-column(sub,'all_time')
                low,high=intervals(values,users)
                dl,dh=intervals(d,users)
                al,ah=intervals(da,users)
                stats.append(dict(period=period,pool=pool,cohort=cohort,user_windows=len(sub),
                    users=len(set(users)),method=method,ndcg=values.mean(),ndcg_lo=low,ndcg_hi=high,
                    delta_fallback=d.mean(),delta_lo=dl,delta_hi=dh,delta_all_time=da.mean(),
                    all_time_delta_lo=al,all_time_delta_hi=ah))
    return stats


def compressed_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with gzip.open(path,'wt',newline='') as stream:
        writer=csv.DictWriter(stream,fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    ratings_path=HERE/'data/raw/ml-latest-small/ratings.csv'
    movies_path=HERE/'data/processed/movielens-enriched/movies.csv'
    movies=load_movies(movies_path)
    ratings=load_ratings(ratings_path,movies)
    archives={'seen70':'movielens-enriched','seen80':'movielens-enriched-80-10-10'}
    checks={k:archived_baseline(movies,ratings,v) for k,v in archives.items()}
    write_json(out/'baseline_verification.json', checks)
    cutoffs=[int(ratings[int(len(ratings)*pct),3]) for pct in ROLLING]
    audit={}
    pool_rows=[]
    all_rows=[]
    for a,(start,end) in enumerate(zip(cutoffs,cutoffs[1:])):
        name=f'roll{round(ROLLING[a]*100)}'
        rows,pools,audit[name]=score_window(movies,ratings,start,end,name)
        all_rows.extend(rows)
        pool_rows.extend(pools)
    decision=choose(all_rows)
    write_json(out/'validation_decision.json',decision)
    print('Frozen before historical replays:',decision,flush=True)
    fallback=decision['fallback']
    stats=summarize(all_rows,fallback,'rolling')
    for name,folder in archives.items():
        info=checks[name]
        export = (name=='seen80' and decision['choice']=='candidate_ranker'
                  and decision['fallback']=='decay365')
        rows,pools,audit[name]=score_window(movies,ratings,info['start'],info['end'],name,folder,
                                           serve_dir=out if export else None)
        apply_fallback(rows,fallback)
        with (HERE/'outputs'/folder/'per_user.csv').open() as stream:
            reference={(int(r['user_id']),r['method']):float(r['ndcg']) for r in csv.DictReader(stream)}
        for r in rows:
            for method,pool,previous in [('all_time','full','popularity'),('legacy','original100','pipeline')]:
                if r['pool']==pool:
                    assert abs(r[method]-reference[r['user'],previous])<1e-10,(name,previous,r['user'])
        stats.extend(summarize(rows,fallback,name))
        all_rows.extend(rows)
        pool_rows.extend(pools)
    compressed_csv(out/'per_user.csv.gz',all_rows)
    write_csv(out/'metrics.csv',stats)
    per_window=[]
    for (window,pool,cohort),rs in group(all_rows,'window','pool','cohort').items():
        per_window.append(dict(window=window,pool=pool,cohort=cohort,count=len(rs),
            **{k:column(rs,k).mean() for k in (*POPULAR,*PERSONAL,*DIAGNOSTICS)}))
    write_csv(out/'per_window.csv',per_window)
    compressed_csv(out/'retrieval_per_user.csv.gz',pool_rows)
    retrieval=[]
    for (window,pool,cohort),rs in group(pool_rows,'window','pool','cohort').items():
        retrieval.append(dict(window=window,pool=pool,cohort=cohort,users=len(rs),
            mean_pool_size=column(rs,'size').mean(),candidate_recall=column(rs,'recall').mean(),
            oracle_ndcg=column(rs,'oracle').mean()))
    write_csv(out/'retrieval.csv',retrieval)
    settings=dict(seed=42,rolling_cutoffs=cutoffs,bootstrap_replicates=3000,
                  protocol_sha256=file_hash(HERE/'ROLLING_PROTOCOL.md'))
    info=manifest('DiscoveryLab',[ratings_path,movies_path],settings,'real_movielens_latest_small')
    info.update(windows=audit,scipy=scipy.__version__,sklearn=sklearn.__version__)
    write_json(out/'manifest.json',info)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
