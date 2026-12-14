from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from lab_common import file_hash, normalize_rows, read_json, seed_all, stable_top, write_json


def standardize(values):
    return (values - values.mean()) / max(values.std(), 1e-8)


def candidate_features(base, trend, ease):
    mf, genre, popularity = base[:, 0], base[:, 1], base[:, 2]
    return np.column_stack((mf, genre, popularity, mf * genre, base[:, 5], trend, ease))


class Factorization(nn.Module):
    def __init__(self, users, items, dimensions):
        super().__init__()
        self.user = nn.Embedding(users, dimensions)
        self.item = nn.Embedding(items, dimensions)
        self.bias = nn.Embedding(items, 1)
        nn.init.normal_(self.user.weight, std=.1)
        nn.init.normal_(self.item.weight, std=.1)
        nn.init.zeros_(self.bias.weight)

    def forward(self, user, item):
        return (self.user(user) * self.item(item)).sum(-1) + self.bias(item).squeeze(-1)


class Recommender:
    def __init__(self, movies, history, seed=42):
        self.movies = movies
        self.ids = np.array(sorted(set(history[:, 1].astype(int))), dtype=int)
        self.item_map = {int(item): i for i, item in enumerate(self.ids)}
        self._index_movie_metadata()
        self.users = sorted(map(int, set(history[:, 0].astype(int))))
        self.user_map = {int(user): i for i, user in enumerate(self.users)}
        self.seen = defaultdict(set)
        self.likes = defaultdict(set)
        self.low_ratings = defaultdict(list)
        self.counts = np.zeros(len(self.ids), dtype=float)
        latest = {}
        for u, i, r, t in history:
            latest[int(u), int(i)] = (r, t)
        for (u, i), (r, _) in latest.items():
            self.seen[u].add(i)
            if r >= 4:
                self.likes[u].add(i)
                self.counts[self.item_map[i]] += 1
            elif r <= 2:
                self.low_ratings[u].append(self.item_map[i])
        self.genre_names = sorted({g for i in self.ids for g in movies[int(i)]['genres'].split('|')
                                   if g != '(no genres listed)'})
        self.genre = normalize_rows([[float(g in movies[int(i)]['genres'].split('|'))
                                      for g in self.genre_names] for i in self.ids])
        self.user_vectors = np.zeros((len(self.users), 1), dtype=np.float32)
        self.item_vectors = np.zeros((len(self.ids), 1), dtype=np.float32)
        self.item_bias = np.zeros(len(self.ids), dtype=np.float32)
        self.ranker = None
        self.candidate_weights = None
        self.seed = seed
        self.losses = []

    def _index_movie_metadata(self):
        # Zero represents an unknown director and never contributes a match.
        directors = {}
        self.director_ids = None
        if any('director' in movie for movie in self.movies.values()):
            codes = []
            for item in self.ids:
                director = self.movies[int(item)].get('director', '').casefold()
                codes.append(directors.setdefault(director, len(directors) + 1) if director else 0)
            self.director_ids = np.asarray(codes)
        self.film_languages = np.array([self.movies[int(i)].get('language', '').casefold()
                                        for i in self.ids])

    def fit(self, dimensions=24, epochs=24, objective='bpr', low_rating_probability=0.):
        if objective not in ('bpr', 'bce'):
            raise ValueError('Unknown objective')
        if not 0 <= low_rating_probability <= 1:
            raise ValueError('Expected a low-rating sampling probability between zero and one')
        seed_all(self.seed)
        rng = np.random.default_rng(self.seed)
        positives = [(self.user_map[u], self.item_map[i]) for u in self.users
                     if len(self.seen[u]) < len(self.ids) for i in sorted(self.likes[u])]
        if not positives:
            raise ValueError('No trainable positive interactions with unseen negative candidates')
        pairs = np.array(positives)
        # Rejection sampling avoids materializing users × catalog unseen-item pools.
        dense_pools = {}
        def sample_negative(user_index):
            user = self.users[int(user_index)]
            if low_rating_probability and self.low_ratings[user] and rng.random() < low_rating_probability:
                return int(rng.choice(self.low_ratings[user]))
            for _ in range(30):
                candidate = int(rng.integers(len(self.ids)))
                if int(self.ids[candidate]) not in self.seen[user]:
                    return candidate
            if user not in dense_pools:
                dense_pools[user] = np.array([j for j,item in enumerate(self.ids) if int(item) not in self.seen[user]])
            return int(rng.choice(dense_pools[user]))
        model = Factorization(len(self.users), len(self.ids), dimensions)
        optimizer = torch.optim.Adam(model.parameters(), lr=.025, weight_decay=1e-5)
        self.losses = []
        for _ in range(epochs):
            epoch_loss = []
            for start in range(0, len(pairs), 1024):
                if start == 0:
                    order = rng.permutation(len(pairs))
                batch = pairs[order[start:start + 1024]]
                negative = np.array([sample_negative(u) for u in batch[:, 0]])
                u, positive, negative = map(torch.as_tensor, (batch[:, 0], batch[:, 1], negative))
                pos, neg = model(u, positive), model(u, negative)
                loss = (torch.nn.functional.softplus(neg - pos).mean() if objective == 'bpr' else
                        (torch.nn.functional.softplus(-pos).mean() + torch.nn.functional.softplus(neg).mean())/2)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                epoch_loss.append(float(loss.detach()))
            self.losses.append(float(np.mean(epoch_loss)))
        self.user_vectors = model.user.weight.detach().numpy().copy()
        self.item_vectors = model.item.weight.detach().numpy().copy()
        self.item_bias = model.bias.weight.detach().numpy().ravel().copy()
        return self

    def features(self, user, liked=None):
        liked = set(liked or []) | self.likes.get(user, set())
        # Canonical order keeps floating-point profile aggregation stable after save/load.
        liked_indices = [self.item_map[i] for i in sorted(liked) if i in self.item_map]
        profile = self.genre[liked_indices].mean(0) if liked_indices else np.zeros(self.genre.shape[1])
        profile /= max(np.linalg.norm(profile), 1e-8)
        content = self.genre @ profile
        popularity = np.log1p(self.counts) / max(np.log1p(self.counts).max(), 1)
        if user in self.user_map and self.likes.get(user):
            scores = self.item_vectors @ self.user_vectors[self.user_map[user]] + self.item_bias
            mf = (scores - scores.mean()) / max(scores.std(), 1e-6)
        else:
            mf = content + popularity
        columns = [mf, content, popularity, content * mf, np.ones(len(self.ids))]
        if self.director_ids is not None:
            counts = np.bincount(self.director_ids[liked_indices], minlength=int(self.director_ids.max()) + 1)
            counts[0] = 0
            columns.append(counts[self.director_ids] / max(len(liked_indices), 1))
        return np.stack(columns, axis=1)

    def recommend(self, user, k=10, method='pipeline', discovery=0., liked=None, candidates=100,
                  film_language=None):
        if k < 1 or not 0 <= discovery <= 1 or candidates < k:
            raise ValueError('Require k>=1, candidates>=k, and discovery in [0,1]')
        if method not in ('popularity', 'decayed_popularity', 'content', 'mf', 'pipeline'):
            raise ValueError('Unknown recommendation method')
        if method == 'decayed_popularity' and self.candidate_weights is None:
            raise ValueError('This model has no stored time-decayed popularity counts')
        x = self.features(user, liked)
        eligible = ~np.isin(self.ids, list(self.seen.get(user, set()) | set(liked or [])))
        if film_language and film_language.strip():
            if not np.any(self.film_languages != ''):
                raise ValueError('This catalog has no film-language metadata')
            eligible &= self.film_languages == film_language.strip().casefold()
        pool = np.flatnonzero(eligible)
        if not len(pool):
            return [], []
        if method == 'popularity':
            scores = self.counts
        elif method == 'decayed_popularity':
            scores = self.decayed_counts
        elif method == 'content':
            scores = x[:, 1] + .05*x[:, 2]
        elif method == 'mf':
            scores = x[:, 0]
        elif self.candidate_weights is not None:
            scores = self.decayed_counts
            if self.likes.get(user):
                ease = standardize(self.ease_scores[self.user_map[user]].astype(float))
                trend = standardize(np.log1p(self.decayed_counts))
                scores = candidate_features(x, trend, ease) @ self.candidate_weights + self.candidate_intercept
        elif not self.likes.get(user) and not any(i in self.item_map for i in (liked or [])):
            # With no preference evidence, empty genre ties must not bias candidate fusion.
            scores = self.counts
            pool = pool[stable_top(scores[pool], self.ids[pool], candidates)]
        else:
            # Candidate union includes learned retrieval, metadata cold-start, and popularity fallback.
            retrieved = set()
            for component in (x[:, 0], x[:, 1], x[:, 2]):
                retrieved.update(pool[stable_top(component[pool], self.ids[pool], candidates)])
            union = np.array(sorted(retrieved))
            # Equal budget: reciprocal-rank fusion of the three candidate generators.
            fusion = np.zeros(len(self.ids))
            for component in (x[:, 0], x[:, 1], x[:, 2]):
                order = union[stable_top(component[union], self.ids[union], len(union))]
                fusion[order] += 1/(60+np.arange(1,len(order)+1))
            pool = union[stable_top(fusion[union], self.ids[union], candidates)]
            scores = x @ self.ranker if self.ranker is not None else x[:,0] + x[:,1]
        candidate_ids = [int(i) for i in self.ids[pool]]
        if discovery == 0:
            selected = pool[stable_top(scores[pool], self.ids[pool], k)]
        else:
            scaled = (scores - scores[pool].min()) / max(np.ptp(scores[pool]), 1e-8)
            novelty = 1 - x[:,2]
            selected = []
            remaining = set(map(int, pool))
            while remaining and len(selected) < k:
                options = np.array(sorted(remaining))
                redundancy = np.max(self.genre[options] @ self.genre[selected].T, axis=1) if selected else np.zeros(len(options))
                utility = (1-discovery)*scaled[options] + discovery*(novelty[options]-redundancy)/2
                chosen = int(options[stable_top(utility, self.ids[options], 1)[0]])
                selected.append(chosen); remaining.remove(chosen)
        reason = 'personalized' if user in self.user_map else 'metadata/popularity fallback'
        if method == 'pipeline' and self.candidate_weights is not None:
            reason = 'candidate-trained ranker' if self.likes.get(user) else '365-day decayed popularity'
        elif method == 'decayed_popularity':
            reason = '365-day decayed popularity'
        results = [dict(self.movies[int(self.ids[j])], score=float(scores[j]), reason=reason) for j in selected]
        return results, candidate_ids

    def save(self, folder, metadata):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        extras = {}
        schema = 2 if self.director_ids is not None else 1
        if self.candidate_weights is not None:
            schema = 3
            extras = dict(candidate_weights=self.candidate_weights, candidate_intercept=self.candidate_intercept,
                          decayed_counts=self.decayed_counts, ease_scores=self.ease_scores)
        np.savez_compressed(folder/'embeddings.npz', user=self.user_vectors, item=self.item_vectors,
                            bias=self.item_bias, counts=self.counts, genre=self.genre,
                            ranker=self.ranker if self.ranker is not None else np.array([]), **extras)
        write_json(folder/'model.json', {'schema': schema, 'array_sha256': file_hash(folder/'embeddings.npz'), 'metadata': metadata, 'ids': self.ids.tolist(),
                   'users': self.users, 'movies': self.movies, 'genre_names': self.genre_names,
                   'seen': {str(u): sorted(v) for u,v in self.seen.items()},
                   'likes': {str(u): sorted(v) for u,v in self.likes.items()}, 'losses': self.losses})

    @classmethod
    def load(cls, folder):
        folder=Path(folder); info=read_json(folder/'model.json')
        if info['schema'] not in (1, 2, 3):
            raise ValueError('Unsupported recommendation artifact version')
        if info.get('array_sha256') and file_hash(folder/'embeddings.npz') != info['array_sha256']:
            raise ValueError('Recommendation artifact checksum mismatch')
        obj=cls.__new__(cls)
        obj.movies={int(k):v for k,v in info['movies'].items()}
        obj.ids=np.array(info['ids']);obj.users=info['users']
        obj.user_map={u:i for i,u in enumerate(obj.users)}
        obj.item_map={int(u):i for i,u in enumerate(obj.ids)}
        obj._index_movie_metadata()
        obj.seen={int(u):set(v) for u,v in info['seen'].items()}
        obj.likes={int(u):set(v) for u,v in info['likes'].items()}
        obj.genre_names=info['genre_names'];obj.losses=info['losses'];obj.metadata=info['metadata']
        with np.load(folder/'embeddings.npz', allow_pickle=False) as arrays:
            obj.user_vectors=arrays['user'];obj.item_vectors=arrays['item'];obj.item_bias=arrays['bias']
            obj.counts=arrays['counts'];obj.genre=arrays['genre'];obj.ranker=arrays['ranker']
            obj.candidate_weights = None
            if info['schema'] == 3:
                obj.candidate_weights = arrays['candidate_weights']
                obj.candidate_intercept = float(arrays['candidate_intercept'].item())
                obj.decayed_counts = arrays['decayed_counts']
                obj.ease_scores = arrays['ease_scores']
                if (obj.candidate_weights.shape != (7,) or obj.director_ids is None
                        or obj.decayed_counts.shape != (len(obj.ids),)
                        or obj.ease_scores.shape != (len(obj.users), len(obj.ids))):
                    raise ValueError('Candidate-trained policy arrays do not match the catalog')
        if not len(obj.ranker): obj.ranker=None
        if obj.ranker is not None and obj.ranker.shape != (5 + int(obj.director_ids is not None),):
            raise ValueError('Ranker weights do not match the catalog features')
        if len(obj.ids)!=len(obj.item_vectors) or len(obj.users)!=len(obj.user_vectors):
            raise ValueError('Inconsistent embedding/index versions')
        return obj


def train_ranker(model, future, seed=42):
    """Independent inner temporal holdout; unobserved candidates are proxy negatives."""
    rng=np.random.default_rng(seed); rows=[]; labels=[]
    positive=defaultdict(set)
    for u,i,r,_ in future:
        if r>=4 and int(i) in model.item_map and int(i) not in model.seen.get(int(u),set()):
            positive[int(u)].add(int(i))
    for u, targets in positive.items():
        x=model.features(u)
        negative=[int(i) for i in model.ids if i not in targets and i not in model.seen.get(u,set())]
        if not negative: continue
        picked=rng.choice(negative, min(len(negative), 4*len(targets)), replace=False).tolist()
        chosen=sorted(targets)+picked
        rows.extend(x[[model.item_map[i] for i in chosen]])
        labels.extend([1]*len(targets)+[0]*len(picked))
    if not rows:
        raise ValueError('Inner temporal split has no ranker training examples')
    seed_all(seed); x=torch.tensor(np.array(rows),dtype=torch.float32);y=torch.tensor(labels,dtype=torch.float32)
    weights=nn.Parameter(torch.zeros(x.shape[1])); opt=torch.optim.Adam([weights],lr=.03)
    for _ in range(160):
        loss=nn.functional.binary_cross_entropy_with_logits(x@weights,y)+.001*(weights**2).sum()
        opt.zero_grad();loss.backward();opt.step()
    return weights.detach().numpy(), {'examples':len(labels),'positives':sum(labels),'final_loss':float(loss.detach())}
