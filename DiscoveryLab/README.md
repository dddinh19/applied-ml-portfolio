# DiscoveryLab — recommendation, ranking, and discovery

A working temporal recommendation pipeline with PyTorch matrix factorization, a separate learned ranker, metadata fallback, and a tunable discovery control.

## Run

```sh
./run.sh discovery demo
./run.sh discovery recommend --user 1 --k 10 --discovery 0.3
./run.sh discovery recommend --user -1 --liked 1 7 13
```

Commands are run from the workspace root. Default outputs are in `DiscoveryLab/outputs/demo/`.

## Pipeline

1. Load ratings and catalog; validate identifiers and rating ranges; retain explicit temporal windows.
2. Use an inner training-period split to fit MF features and train a logistic relevance ranker on subsequent positives versus unobserved proxy negatives.
3. Compare BPR and pointwise BCE matrix factorization on the validation window.
4. Compare discovery gains 0, 0.15, 0.3, and 0.5 on validation, retaining at least 95% of the no-diversity NDCG and maximizing diversity among qualifying settings.
5. Refit the selected MF objective using history through the end of validation; keep test labels out of training and selection.
6. Evaluate popularity, genre profile, MF, and retrieval-plus-ranking on the same test population.
7. Save the model and verify identical recommendations after reload.

Candidates combine MF, genre, and popularity results with reciprocal rank fusion under one bounded candidate budget. The learned ranker orders those candidates. Discovery reranking trades relevance against novelty and genre redundancy.

For unknown users, liked movies form a genre profile; without likes, the fallback uses popularity. Every historically rated movie is excluded, including disliked ones.

## Real MovieLens data

Obtain [MovieLens from GroupLens](https://grouplens.org/datasets/movielens/25m/) and follow its data terms. The supplied files are `ratings.csv` and `movies.csv`.

Example template; replace timestamps with boundaries selected for your actual data:

```sh
./run.sh discovery run \
  --ratings DiscoveryLab/data/raw/ml-25m/ratings.csv \
  --movies DiscoveryLab/data/raw/ml-25m/movies.csv \
  --train-end 1514764800 \
  --validation-end 1546300800 \
  --test-end 1572566400 \
  --max-users 2000 --epochs 24 --dimensions 24 \
  --k 10 --candidates 100 \
  --output DiscoveryLab/outputs/movielens_first_run
```

These example dates are not a verified evaluation recommendation. The program rejects empty windows. `--max-users` samples whole users with a fixed seed and keeps all their timestamps; omit it to use all supplied users. Ratings are streamed into numeric arrays; no full users-by-catalog negative matrix is created.

MovieLens 25M at full scale has not been benchmarked here. Training remains CPU/single-machine, uses in-memory interactions, and uses exact item scoring. Measure memory and runtime on a bounded subset first.

## Evaluation semantics

- Historical data is strictly before the cutoff; future windows include their start and exclude their end.
- Positives use rating >= 4. Relevance targets are unique per user.
- Catalog availability is approximated by historical observation. Future-only items and watched targets are counted separately.
- Users without an eligible positive are counted and excluded from Recall/NDCG averages.
- Warm/cold and short/long-history slices are reported where present.
- Recall uses the full eligible target set; NDCG uses binary gains for recommendation.
- Candidate recall distinguishes retrieval loss from final ranking loss.
- Paired bootstrap NDCG deltas versus popularity use matching users.
- User-bootstrap intervals assume independent users; this is offline preference prediction, not causal satisfaction.

## Artifacts

`REPORT.md`, `metrics.json`, `per_user.csv`, `manifest.json`, and `model/{model.json,embeddings.npz}`.

Synthetic fixtures deliberately have genre preference clusters. Their strong personalization results must not be presented as MovieLens results. See [the generated report](outputs/demo/REPORT.md).


## Real run included in this workspace

The existing MovieLens latest-small files were found in your Downloads folder and copied with their original README to `data/raw/ml-latest-small/`. All 100,836 ratings from 610 users were included. Global timestamp quantiles selected the train/validation boundaries before inspecting model outcomes. See [the real-data report](outputs/movielens-small/REPORT.md) and [experiment interpretation](EXPERIMENTS.md).

To use that trained model:

```sh
./run.sh discovery recommend --model DiscoveryLab/outputs/movielens-small/model --user 1
```

The local server selects this real model automatically. The benchmark is a development evaluation: it was also used to catch and fix save/load reproducibility and cold-fallback issues. A fresh confirmatory holdout would be needed before making a stronger generalization claim.

## Director and film language

The enriched catalog in `data/processed/movielens-enriched/movies.csv` retains every MovieLens row. It adds an IMDb ID, a director, and the listed film language. The accompanying `provenance.json` records the source subset, join, and coverage. Missing values are blank.

When the input catalog includes a `director` column, the ranker learns one additional feature. For each candidate it counts the user's liked titles with that director and divides by the number of known catalog titles the user liked. Unknown directors contribute zero matches. The candidate generators still use collaborative score, genre, and popularity.

A viewer can request a film language. This filters eligible movies before retrieval, including for a new user. Only movies with a matching listed language qualify. Availability of specific dubbing or subtitle tracks would require provider data. The offline MovieLens evaluation has no viewer-declared preferences and leaves the filter unset.

```sh
./run.sh discovery recommend --model DiscoveryLab/outputs/movielens-enriched/model --user 1 --film-language Korean
./run.sh serve --discovery DiscoveryLab/outputs/movielens-enriched
```

The browser offers the languages present in the selected catalog. The HTTP endpoint accepts `film_language`. To reproduce the enriched training run, use the enriched movies CSV, the original ratings CSV, and the configuration in `outputs/movielens-enriched/manifest.json`.

## Rolling chronological comparison

The four-window follow-up selected popularity with a 365-day half-life for new users and a ranker trained on historical candidate lists for users with past likes. Standalone EASE scored nearly as well on validation. The two previously seen tests leave the extra gain from personalization uncertain. The report includes the cohort scores, paired intervals, retrieval diagnostics, ablations, and commands to reproduce the run or load the selected model. [Experiment results](ROLLING_RESULTS.md) · [Selection protocol](ROLLING_PROTOCOL.md)
