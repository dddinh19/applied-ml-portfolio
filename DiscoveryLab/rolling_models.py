"""Scorers for the chronological comparison. All arrays are indexed by the historical catalog."""
from collections import defaultdict

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.linear_model import LogisticRegression

from lab_common import stable_top
from .model import Recommender, candidate_features, standardize

DAY = 86400
POPULAR = ('all_time', 'recent365', 'decay90', 'decay365', 'decay730')
RANKERS = ('catalog_ranker', 'candidate_ranker', 'candidate_no_metadata')
# M, G, log-count, M*G, director match, recent log-count, EASE similarity
NO_METADATA = [0, 2, 5, 6]
DIAGNOSTICS = ('matched_catalog_negatives', 'candidate_no_ease', 'candidate_no_trend')
FEATURE_SUBSETS = {'candidate_no_metadata': NO_METADATA, 'candidate_no_ease': list(range(6)),
                   'candidate_no_trend': [0, 1, 2, 3, 4, 6]}


def temporal_counts(model, history, cutoff):
    latest = {(int(u), int(i)): (r, t) for u, i, r, t in history}
    indices, ages = [], []
    for (_, movie), (rating, timestamp) in latest.items():
        if rating >= 4:
            indices.append(model.item_map[movie])
            ages.append((cutoff - timestamp) / DAY)
    age = np.asarray(ages)
    def tally(weights):
        return np.bincount(indices, weights=weights, minlength=len(model.ids))
    counts = {'all_time': model.counts, 'recent365': tally(age <= 365)}
    for days in (90, 365, 730):
        counts[f'decay{days}'] = tally(np.exp2(-age / days))
    return counts


def ease_unseen_scores(model, ridges):
    # For an unseen (u,i), EASE predicts -(X P)[u,i] / P[i,i],
    # P=(X.T X + ridge I)^-1. The user-space solve avoids an item-square matrix.
    x = np.zeros((len(model.users), len(model.ids)), dtype=float)
    for user, likes in model.likes.items():
        x[model.user_map[user], [model.item_map[i] for i in likes]] = 1
    gram = x @ x.T
    scores = {}
    for ridge in ridges:
        h = cho_solve(cho_factor(gram + ridge * np.eye(len(x))), x)
        diagonal = (1 - np.einsum('ui,ui->i', x, h)) / ridge
        scores[ridge] = (x - h / diagonal).astype('float32')
    return scores


def top(indices, scores, ids, k):
    return indices[stable_top(scores[indices], ids[indices], k)]


def fused_pool(eligible, signals, ids):
    union = np.unique(np.concatenate([top(eligible, s, ids, 100) for s in signals]))
    total = np.zeros(len(ids))
    weights = 1 / (60 + np.arange(1, len(union) + 1))
    for scores in signals:
        total[top(union, scores, ids, len(union))] += weights
    return top(union, total, ids, 100)


def targets_for(model, future):
    targets = defaultdict(set)
    for u, i, r, _ in future:
        u, i = int(u), int(i)
        if r >= 4 and i in model.item_map and i not in model.seen.get(u, ()):
            targets[u].add(i)
    return targets


class Snapshot:
    def __init__(self, movies, history, cutoff, *, inner=False):
        self.model = Recommender(movies, history, 42).fit(24, 24)
        self.low_model = None if inner else Recommender(movies, history, 42).fit(
            24, 24, low_rating_probability=.5)
        self.ease = ease_unseen_scores(self.model, [200] if inner else [50, 200])
        self.counts = temporal_counts(self.model, history, cutoff)
        self.pop_z = {k: standardize(np.log1p(v)) for k, v in self.counts.items()}

    def for_user(self, user):
        m = self.model
        eligible = np.flatnonzero(~np.isin(m.ids, list(m.seen.get(user, ()))))
        scores = dict(self.counts)
        if not m.likes.get(user):
            old = top(eligible, m.counts, m.ids, 100)
            new = fused_pool(eligible, [m.counts, self.counts['decay365']], m.ids)
            return eligible, old, new, scores, None
        x = m.features(user)
        mf, genre, pop = x[:, 0], x[:, 1], x[:, 2]
        old = fused_pool(eligible, [mf, genre, pop], m.ids)
        new = fused_pool(eligible, [mf, genre, pop, self.counts['decay365']], m.ids)
        scores['bpr'] = mf
        for ridge, predictions in self.ease.items():
            scores[f'ease{ridge}'] = standardize(predictions[m.user_map[user]].astype(float))
        ez = scores['ease200']
        features = candidate_features(x, self.pop_z['decay365'], ez)
        if self.low_model is not None:
            low = self.low_model.features(user)[:, 0]
            scores['bpr_low'] = low
            for trend in ('recent365', 'decay365'):
                for weight in (.25, .5):
                    scores[f'bpr_{trend}_{weight:g}'] = weight * mf + (1-weight) * self.pop_z[trend]
            scores['low_decay365_0.5'] = .5 * (low + self.pop_z['decay365'])
            scores['ease200_decay365_0.5'] = .5 * (ez + self.pop_z['decay365'])
        return eligible, old, new, scores, features


def historical_rankers(movies, history, outer_cutoff):
    times = history[:, 3]
    boundaries = [int(times[int(len(times)*f)]) for f in (.6, .8)] + [outer_cutoff]
    data = defaultdict(list)
    rng = np.random.default_rng(42)
    matched_rng = np.random.default_rng(43)
    audit = []
    for start, end in zip(boundaries, boundaries[1:]):
        prefix = history[times < start]
        following = history[(times >= start) & (times < end)]
        snap = Snapshot(movies, prefix, start, inner=True)
        m = snap.model
        count_users = 0
        for u, targets in sorted(targets_for(m, following).items()):
            if not m.likes.get(u):
                continue
            eligible, _, pool, _, x = snap.for_user(u)
            labels = np.isin(m.ids, sorted(targets))
            pos = eligible[labels[eligible]]
            pos = rng.choice(pos, min(len(pos), 100), replace=False)
            neg = eligible[~labels[eligible]]
            neg = rng.choice(neg, min(len(neg), 4*len(pos), 100-len(pos)), replace=False)
            matched_pos = pool[labels[pool]]
            matched_neg = matched_rng.choice(eligible[~labels[eligible]], len(pool)-len(matched_pos),
                                            replace=False)
            for name, rows in [('catalog_ranker', np.r_[pos, neg]), ('candidate_ranker', pool),
                               ('matched_catalog_negatives', np.r_[matched_pos, matched_neg])]:
                data[name].append((x[rows], labels[rows]))
            count_users += 1
        audit.append(dict(feature_cutoff=start, label_end=end, users=count_users))
    models = {}
    sizes = {}
    for name in (*RANKERS, *DIAGNOSTICS):
        source = 'candidate_ranker' if name in FEATURE_SUBSETS else name
        xx, yy = zip(*data[source])
        x, y = np.vstack(xx), np.concatenate(yy)
        if name in FEATURE_SUBSETS:
            x = x[:, FEATURE_SUBSETS[name]]
        models[name] = LogisticRegression(C=1, solver='lbfgs', max_iter=500).fit(x, y)
        sizes[name] = dict(rows=len(y), positives=int(y.sum()))
    return models, dict(snapshots=audit, training=sizes)
