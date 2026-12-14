# DiscoveryLab chronological recommender comparison

**Use popularity with a 365-day half-life as the fallback. For returning users with a recorded like, the validation rule selected a logistic ranker trained on historical recommendation lists.** The fallback accounts for most of the overall gain. Personalization added 0.0400 NDCG@10 for returning users on rolling validation, or 0.0104 averaged across everyone. Standalone EASE scored within 0.0007 of the ranker for returning users. Both previously inspected test periods leave the incremental benefit of personalization uncertain.

## What was predicted

At each cutoff the system recommends ten movies. A hit is a previously unrated movie in the historical catalog that the user rates at least four stars in the following window. Earlier hits in the top ten earn more credit. NDCG@10 divides that credit by the maximum possible for that user's eligible likes. Users need at least one such like to enter the evaluation. People who never return to rate a movie, and those who return but record no eligible like, are outside the measured population.

All scorers receive the same eligible movies per user within each comparison. A movie enters the catalog after its first recorded rating. Any earlier rating by the target user excludes the movie, regardless of stars. Returning users have at least one earlier rating. All eligible returning users in these six windows also had an earlier like. New users have no earlier rating. The language filter and discovery adjustment were off.

The data are MovieLens latest-small, with 100,836 rating events from 610 users. Validation used four expanding histories and the next disjoint 10% of events after each. The last validation window ended March 22, 2016, before either historical test began. A person's score counts once per eligible cutoff. The 312 validation observations came from 253 distinct people. There were 81 returning observations from 46 distinct people and 231 first appearances. A person can first be new and later return. [Selection protocol](ROLLING_PROTOCOL.md) · [Cutoffs, counts and training audit](outputs/rolling-comparison/manifest.json)

## Baseline verification and main results

Lifetime popularity counts distinct users whose latest pre-cutoff rating for the movie is at least four, breaking ties by ascending movie ID. The independent recomputation matched every ordered top ten and every user's NDCG in the two archived popularity reports. The runner also reproduced the archived pipeline's per-user NDCG on its original candidate pool. Its original overall scores were 0.2908 and 0.2834. [Baseline verification](outputs/rolling-comparison/baseline_verification.json)

| Period | Eligible group | Observations | Lifetime popularity | 365-day decay | Selected policy | Selected minus decay, paired 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Rolling validation | Returning | 81 | 0.1018 | 0.1598 | **0.1998** | +0.0400 [0.0177, 0.0664] |
| | New | 231 | 0.3112 | 0.3584 | 0.3584 | 0 by construction |
| | Overall | 312 | 0.2568 | 0.3069 | **0.3173** | +0.0104 [0.0041, 0.0170] |
| Previously seen 70/15/15 | Returning | 29 | 0.1350 | 0.1965 | 0.1979 | +0.0014 [−0.0477, 0.0500] |
| | New | 66 | 0.3779 | 0.4133 | 0.4133 | 0 by construction |
| | Overall | 95 | 0.3037 | 0.3471 | 0.3476 | +0.0004 [−0.0149, 0.0149] |
| Previously seen 80/10/10 | Returning | 25 | 0.1008 | 0.1556 | 0.2052 | +0.0497 [−0.0194, 0.1197] |
| | New | 47 | 0.3946 | 0.4450 | 0.4450 | 0 by construction |
| | Overall | 72 | 0.2926 | 0.3445 | 0.3617 | +0.0172 [−0.0060, 0.0455] |

Scores use the full eligible catalog. Intervals come from 3,000 paired bootstrap draws of user IDs with seed 42. Every draw keeps a person's windows and both model scores together. The intervals describe variation across sampled users. They omit selection among multiple methods, variability across training seeds and uncertainty about future time periods. The two historical tests overlap and end in September 2018. They had already been examined in earlier project work. The decision file was written after rolling validation and before scoring alternative methods on either replay. [Metrics and score intervals for every method, candidate pool and cohort](outputs/rolling-comparison/metrics.csv) · [Frozen decision](outputs/rolling-comparison/validation_decision.json)

### Where the improvement came from

A like today gives a movie one vote under 365-day decay. A like one year ago gives it half a vote, two years ago a quarter. Replacing lifetime popularity increased **overall** validation NDCG by 0.0500 [0.0323, 0.0672] and improved all four windows. For **new users**, decay improved validation NDCG by 0.0473 [0.0245, 0.0680]. The corresponding new-user gains on the two replays were 0.0355 [0.0004, 0.0699] and 0.0504 [0.0231, 0.0788].

The returning-user advantage of the selected ranker over decay was positive at every validation cutoff. At the earliest cutoff the difference was 0.0106. At the latest it was 0.0556. Only 81 of 312 validation observations could benefit from personalization. That explains why a returning-user gain of 0.0400 translated into an overall gain of 0.0104.

| Validation period (UTC, end exclusive) | Eligible returning users | 365-day decay | Selected ranker |
|---|---:|---:|---:|
| June 2005 – August 2007 | 22 | 0.1306 | 0.1412 |
| August 2007 – November 2009 | 20 | 0.1568 | 0.1940 |
| November 2009 – August 2013 | 24 | 0.1581 | 0.2179 |
| August 2013 – March 2016 | 15 | 0.2091 | 0.2647 |

## Which methods helped

The fallback was selected on overall NDCG across five alternatives. Overall scores were 0.2568 for lifetime counts, 0.2723 for a hard one-year window, and 0.2465, 0.3069 and 0.3040 for half-lives of 90, 365 and 730 days. All personalized comparisons below use the selected fallback when no past like is available.

| Personalization experiment | Returning validation NDCG@10 |
|---|---:|
| 365-day decay alone | 0.1598 |
| Matrix factorization with ordinary BPR | 0.1518 |
| BPR drawing half of negatives from explicit low ratings when available | 0.1215 |
| BPR blended with the hard one-year count, 25% / 50% BPR | 0.1779 / 0.1779 |
| BPR blended with 365-day decay, 25% / 50% BPR | 0.1811 / 0.1751 |
| Explicit-negative BPR blended 50/50 with decay | 0.1651 |
| EASE item–item collaborative filtering, ridge 50 / 200 | 0.1991 / 0.1992 |
| EASE-200 blended 50/50 with decay | 0.1928 |
| Logistic ranker trained on catalog examples | 0.1767 |
| Logistic ranker trained on retrieved examples, without genre, director or their genre–BPR interaction | 0.1914 |
| Logistic ranker trained on retrieved examples, all seven features | **0.1998** |

BPR used 24 latent dimensions and 24 epochs. Its usual negative was an unrated movie. The explicit-negative version sampled a movie rated at most two stars with probability 0.5 for users who had one and otherwise drew an unrated movie. That change lowered the observed score. Blending 25% ordinary BPR with 75% standardized log-decayed popularity improved on decay by 0.0213 [0.0049, 0.0392]. EASE used binary historical likes to learn how the movies a person liked predict other movies. EASE-200 exceeded decay by 0.0394 [0.0069, 0.0726]. The selected ranker's advantage over standalone EASE-200 was only 0.00065 [−0.03144, 0.02989]. These data give no reliable ordering between those two.

### What the ranker learned from

For each validation cutoff, two earlier snapshots inside its training history generated top-100 lists. At each snapshot the model computed features using preceding ratings, then labeled candidates using only the following segment of ratings. Both label segments ended by the outer cutoff. Candidates that later received an eligible like were positive. An unlabeled candidate could be a movie the person never encountered. MovieLens has no recommendation-impression log.

The regularized logistic model used a standardized BPR score, genre similarity to the user's likes, scaled log lifetime popularity, the BPR–genre interaction, the fraction of liked movies with the candidate's director, standardized log decayed popularity, and standardized EASE-200. Fitting on lists teaches the model to distinguish among movies that retrieval would plausibly recommend. At prediction time the saved model can afford to score every eligible movie in this dataset. Genre and director come from the fixed catalog. Director and language coverage is 2,542 of 9,742 movies and favors prominent films. Language was an optional serving filter. [Model and feature implementation](rolling_models.py) · [Metadata provenance](data/processed/movielens-enriched/provenance.json)

The difference between the two training recipes was 0.0231 [0.0029, 0.0462] in favor of retrieved examples. The recipes differ in both their positives and their negatives. Three additional diagnostics were run **after selection**. They did not enter the decision.

| Diagnostic | Returning validation NDCG@10 | What it tells us |
|---|---:|---|
| Keep the same retrieved positives and the same number of negatives per person, sample negatives from the catalog | 0.1860 | Retrieved negatives added 0.0138; the interval [−0.0042, 0.0308] includes zero. The isolated negative-sampling effect is uncertain. |
| Remove the EASE feature, keep the same training lists | 0.2016 | The full model's difference was −0.0018 [−0.0147, 0.0108]. A cheaper ranker is worth confirming on fresh data. |
| Remove the decayed-popularity feature, keep the same training lists | 0.1456 | Including the trend feature added 0.0542 [0.0225, 0.0873]. This was the largest measured feature-removal effect. |

## Retrieval versus ranking

Candidate recall is the fraction of a user's eligible future likes that enters the pool. Oracle NDCG@10 puts every retrieved relevant movie first, giving the best ranking possible within that pool. Actual NDCG uses the **same fitted ranker** in all three rows. Both shortlists have a budget of 100. The original fuses BPR, genre and lifetime-popularity rankings. The trend shortlist adds the decayed-popularity ranking to that fusion.

| Pool, rolling validation for returning users | Candidate recall | Oracle NDCG@10 | Actual NDCG@10 |
|---|---:|---:|---:|
| Original 100 | 0.1919 | 0.5086 | 0.1922 |
| Trend-aware 100 | 0.2468 | 0.5744 | 0.2026 |
| Full eligible catalog | 1.0000 | 1.0000 | 0.1998 |

Adding decay to retrieval brought more relevant movies into the same 100 slots. The gain in recall repeated on both previously seen splits, from 0.2117 to 0.2898 and from 0.1775 to 0.2537. The selected ranker still fell well below the oracle on the retrieved pool, so ordering also leaves room to improve. Adding thousands of eligible candidates gives the scorer more opportunities to rank an irrelevant movie highly. The small numerical advantage of the trend shortlist over full-catalog scoring was diagnostic. The predeclared serving comparison used the full catalog. [Retrieval by cutoff](outputs/rolling-comparison/retrieval.csv) · [NDCG by cutoff and pool](outputs/rolling-comparison/per_window.csv)

## Reproduce and use the saved policy

Run these commands from the parent `New direction` folder. The runner requires a fresh output directory and reads the original local data, enriched catalog, and archived baselines. The environment used Python 3.11, NumPy 2.2.6, PyTorch 2.8.0, SciPy 1.16.3 and scikit-learn 1.5.0. The manifest records data, code and protocol hashes. A second execution reproduced the frozen decision and every field of all 504 original metric-summary rows after the three diagnostics were added. [Dependencies](requirements-rolling.txt) · [Experiment runner](rolling_experiment.py) · [Manifest](outputs/rolling-comparison/manifest.json)

```sh
.venv-ml/bin/python -m DiscoveryLab.rolling_experiment --output DiscoveryLab/outputs/rolling-reproduction
./run.sh discovery recommend --model DiscoveryLab/outputs/rolling-comparison/model --user 1
./run.sh discovery recommend --model DiscoveryLab/outputs/rolling-comparison/model --user 999999
./run.sh discovery recommend --model DiscoveryLab/outputs/rolling-comparison/model --user 1 --method decayed_popularity
./run.sh serve --discovery DiscoveryLab/outputs/rolling-comparison
```

The saved policy was fit on the history preceding the June 21, 2017 replay cutoff. Its default `pipeline` method uses the ranker for users with at least one historical like and 365-day decay for everyone else. The runner reloaded the saved model and matched the ordered top ten for all 72 eligible users. The CLI and local API also returned identical results for a known user, a new user, and a new user requesting Korean-language films. The project regression suite reported 27 passes and one skip. The commands select the new model explicitly. Older archived models are still available under their original paths. [Saved model configuration](outputs/rolling-comparison/model/model.json) · [Per-user scores](outputs/rolling-comparison/per_user.csv.gz) · [Per-user retrieval](outputs/rolling-comparison/retrieval_per_user.csv.gz)

## What needs fresh data

The evidence for updating popularity is stronger than the evidence for choosing a particular personalized architecture. Only 46 distinct returning users contributed to rolling validation. The two replays have 29 and 25 eligible returning users. All 72 eligible users in the later test also appear among the 95 in the earlier test. Selection across several methods also makes the highest validation score optimistic. Explicit ratings record what users chose to rate. They do not establish what a viewer would click, watch or enjoy if shown a recommendation.

GroupLens offers MovieLens 32M with ratings extending into October 2023. The Mac had only copies of latest-small, and direct download attempts could not resolve the hosts. Consequently there is no independent benchmark result in this report. A feasible confirmation would freeze the selected policy, decayed popularity and standalone EASE before scoring a calendar period after September 2018, with user inclusion fixed before seeing outcomes. Pre-2018 training history can overlap without reusing the same evaluation events. The current dense user-space EASE solve and stored user-by-movie predictions fit Small. A documented, deterministic user sample or a scalable solver is needed before running that recipe on 32M. Evaluating actual recommendation impact would also require impression and outcome logs. [Official MovieLens 32M release](https://grouplens.org/datasets/movielens/32m/) · [Dataset README](https://files.grouplens.org/datasets/movielens/ml-32m-README.html)
