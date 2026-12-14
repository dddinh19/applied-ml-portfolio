# Fresh-date MovieLens 32M check

On the January–June 2023 calendar holdout, EASE was the highest observed scorer and the selected DiscoveryLab ranker also scored above decayed popularity. Neither paired difference over decay excludes zero. Keep the current ranker as the working implementation; the fresh check supports EASE as the simpler challenger, not a demonstrated replacement.

| Cohort | Eligible users | Lifetime popularity | 365-day decay | Selected logistic ranker | EASE-200 |
|---|---:|---:|---:|---:|---:|
| Returning | 59 | 0.0759 | 0.0802 | 0.1027 | **0.1230** |
| New | 29 | 0.4423 | 0.4536 | 0.4536 | 0.4536 |
| All | 88 | 0.1967 | 0.2033 | 0.2183 | **0.2319** |

For returning users, ranker minus decay was +0.0225 (paired bootstrap 95% interval −0.0034 to +0.0498); EASE minus decay was +0.0428 (−0.0067 to +0.0952). All 59 eligible returning users had a historical like, and the two personalized methods fell back to decay for new users.

See the frozen protocol for the deterministic 2,500-user sample, shared sample-derived catalog, and zero director feature during refitting and scoring. There were 387,139 pre-cutoff ratings and 7,201 ratings in the holdout among those sampled users. These are fresh dates, not known disjoint people and not a full MovieLens 32M run. Official CSV bytes matched the GroupLens checksums.

Reproduce from the parent folder with `.venv-ml/bin/python -m DiscoveryLab.fresh_holdout --output DiscoveryLab/outputs/fresh-32m-2023-reproduction`. Exact counts, training cutoffs and paired intervals are in `outputs/fresh-32m-2023/summary.json`; per-user NDCG is in `outputs/fresh-32m-2023/per_user.csv.gz`.
