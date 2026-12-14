from __future__ import annotations
import numpy as np
import csv
from lab_common import load_table, write_csv, write_json


def load_movies(path):
    rows = load_table(path)
    movies = {}
    for row in rows:
        item = int(row['movieId'])
        if item in movies:
            raise ValueError(f'Duplicate movieId: {item}')
        movies[item] = {'movieId': item, 'title': row['title'], 'genres': row['genres']}
        for field in ('director', 'language'):
            if field in row:
                movies[item][field] = (row[field] or '').strip()
    if not movies:
        raise ValueError('Movie catalog is empty')
    return movies


def load_ratings(path, movies, max_users=None, seed=42):
    selected = None
    if max_users is not None:
        if max_users < 1: raise ValueError('max_users must be positive')
        with path.open(newline='',encoding='utf-8-sig') as stream:
            users=sorted({int(r['userId']) for r in csv.DictReader(stream)})
        rng=np.random.default_rng(seed)
        selected=set(map(int,rng.choice(users,min(max_users,len(users)),replace=False)))
    def values():
        with path.open(newline='',encoding='utf-8-sig') as stream:
            reader=csv.DictReader(stream)
            if not {'userId','movieId','rating','timestamp'} <= set(reader.fieldnames or []):
                raise ValueError('Missing MovieLens rating columns')
            for row in reader:
                u=int(row['userId'])
                if selected is not None and u not in selected:continue
                yield from (u,int(row['movieId']),float(row['rating']),int(row['timestamp']))
    ratings = np.fromiter(values(),dtype=float).reshape(-1,4)
    if ratings.ndim != 2 or ratings.shape[1] != 4 or not np.isfinite(ratings).all():
        raise ValueError('Ratings must be nonempty, finite numeric rows')
    if np.any((ratings[:, 2] < .5) | (ratings[:, 2] > 5)):
        raise ValueError('MovieLens ratings must be between 0.5 and 5')
    unknown = set(ratings[:, 1].astype(int)) - set(movies)
    if unknown:
        raise ValueError(f'Ratings reference {len(unknown)} absent catalog items')
    return ratings[np.argsort(ratings[:, 3], kind='stable')]


def split(ratings, start, end):
    if not start < end:
        raise ValueError('Each evaluation end must be after its cutoff')
    history = ratings[ratings[:, 3] < start]
    future = ratings[(ratings[:, 3] >= start) & (ratings[:, 3] < end)]
    if not len(history) or not len(future):
        raise ValueError('Temporal split has empty history or future; choose valid cutoffs')
    return history, future


def generate_demo(folder, seed=42, users=240, items=180):
    """Deliberately synthetic preference clusters; not MovieLens evidence."""
    rng = np.random.default_rng(seed)
    genres = ['Drama', 'Comedy', 'Thriller', 'Adventure', 'Romance', 'Science Fiction']
    movies = []
    for i in range(items):
        g = [genres[i % len(genres)]]
        if i % 4 == 0:
            g.append(genres[(i + 1) % len(genres)])
        movies.append({'movieId': i + 1, 'title': f'Synthetic {g[0]} Film {i+1:03d}', 'genres': '|'.join(g)})
    rows = []
    for u in range(1, users + 1):
        preferred = (u - 1) % len(genres)
        preference = np.array([2.0 if i % len(genres) == preferred else .1 for i in range(items)])
        weights = np.exp(preference + .35 / np.sqrt(np.arange(items) + 1))
        chosen = rng.choice(items, 44, replace=False, p=weights / weights.sum())
        times = np.r_[rng.uniform(2, 30, 28), rng.uniform(32, 39, 8), rng.uniform(42, 49, 8)]
        for i, t in zip(chosen, times):
            base = 4.5 if i % len(genres) == preferred else 2.8
            rating = float(np.clip(np.round((base + rng.normal(0, .55))*2)/2, .5, 5))
            rows.append({'userId': u, 'movieId': int(i + 1), 'rating': rating,
                         'timestamp': int(1700000000 + t * 86400)})
    for i in range(items):
        rows.append({'userId': users + 1, 'movieId': i + 1, 'rating': 3,
                     'timestamp': 1700000000 + i})
    write_csv(folder / 'movies.csv', movies)
    write_csv(folder / 'ratings.csv', rows)
    config = {'data_kind': 'synthetic_demo', 'seed': seed,
              'train_end': 1700000000 + 31 * 86400,
              'validation_end': 1700000000 + 40 * 86400,
              'test_end': 1700000000 + 51 * 86400}
    write_json(folder / 'provenance.json', config)
    return config
