"""Run from New direction: .venv-ml/bin/python -m DiscoveryLab.fresh_holdout."""
import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from lab_common import ndcg, write_json
from .data import load_movies
from .model import Recommender, candidate_features, standardize
from .rolling_models import (ease_unseen_scores, historical_rankers, targets_for,
                             temporal_counts, top)
from .rolling_experiment import intervals, compressed_csv

HERE = Path(__file__).resolve().parent
RATING_MD5 = "cf12b74f9ad4b94a011f079e26d4270a"
MOVIE_MD5 = "0df90835c19151f9d819d0822e190797"
CUTOFF, END = [int(datetime(2023, m, 1, tzinfo=timezone.utc).timestamp()) for m in (1, 7)]
METHODS = ("all_time", "decay365", "selected", "ease200")


def sampled_events(path, users):
    # Work in binary to avoid decoding millions of rows that are outside the sample.
    def rows():
        with path.open("rb") as f:
            assert next(f).strip() == b"userId,movieId,rating,timestamp"
            for line in f:
                u, rest = line.split(b",", 1)
                if int(u) not in users:
                    continue
                i, r, t = rest.split(b",")
                if int(t) < END:
                    yield int(u), int(i), float(r), int(t)
    a = np.fromiter(rows(), dtype=np.dtype((np.float64, 4))).reshape(-1, 4)
    return a[np.argsort(a[:, 3], kind="stable")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = HERE / "data/raw/ml-32m"
    for file, expected in (("ratings.csv", RATING_MD5), ("movies.csv", MOVIE_MD5)):
        with (raw / file).open("rb") as stream:
            assert hashlib.file_digest(stream, "md5").hexdigest() == expected, file
    args.output.mkdir(parents=True, exist_ok=False)
    users = set(np.random.default_rng(42).choice(np.arange(1, 200949), 2500, replace=False))
    a = sampled_events(raw / "ratings.csv", users)
    h, f = a[a[:, 3] < CUTOFF], a[a[:, 3] >= CUTOFF]
    print(f"Sampled history: {len(h)} events; holdout: {len(f)} events. Fitting ranker.", flush=True)
    movies = load_movies(raw / "movies.csv")
    for movie in movies.values():
        movie["director"] = ""

    rankers, audit = historical_rankers(movies, h, CUTOFF)
    print("Historical rankers fitted; fitting full history.", flush=True)
    model = Recommender(movies, h, 42).fit(24, 24)
    counts = temporal_counts(model, h, CUTOFF)
    ez_raw = ease_unseen_scores(model, [200])[200]
    trend = standardize(np.log1p(counts["decay365"]))
    rows = []
    for user, items in sorted(targets_for(model, f).items()):
        valid = np.flatnonzero(~np.isin(model.ids, list(model.seen.get(user, ()))))
        scores = {k: counts[k] for k in METHODS[:2]}
        scores.update(selected=scores["decay365"], ease200=scores["decay365"])
        warm = bool(model.likes.get(user))
        if warm:
            ez = standardize(ez_raw[model.user_map[user]].astype(float))
            x = candidate_features(model.features(user), trend, ez)
            scores.update(selected=rankers["candidate_ranker"].decision_function(x), ease200=ez)
        target = dict.fromkeys(items, 1)
        record = dict(user=user, returning=user in model.user_map, prior_like=warm)
        for key, score in scores.items():
            record[key] = ndcg(model.ids[top(valid, score, model.ids, 10)], target, 10)
        rows.append(record)
    results = {}
    for label, subset in {
        "overall": rows, "returning": [r for r in rows if r["returning"]],
        "new": [r for r in rows if not r["returning"]],
        "prior_like": [r for r in rows if r["prior_like"]],
        "no_prior_like": [r for r in rows if not r["prior_like"]],
    }.items():
        out = dict(n=len(subset))
        if subset:
            v = {k: np.array([r[k] for r in subset]) for k in METHODS}
            ids = np.array([r["user"] for r in subset])
            out.update({k: float(a.mean()) for k,a in v.items()})
            for k in ("selected", "ease200", "all_time"):
                a = v[k] - v["decay365"]
                out[k + "_minus_decay"] = [float(a.mean()), *map(float, intervals(a, ids))]
        results[label] = out
    write_json(args.output / "summary.json", dict(cutoff=CUTOFF, end=END, sampled_users=len(users),
        catalog=len(model.ids), history_events=len(h), holdout_events=len(f),
        holdout_active_users=len(np.unique(f[:,0])), train_audit=audit, results=results))
    compressed_csv(args.output / "per_user.csv.gz", rows)
    print(results, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
