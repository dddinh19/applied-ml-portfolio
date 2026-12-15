# Applied ML Portfolio

Three Python projects on recommendation, product search, and evaluation from logged feedback. Results are offline; this repository does not claim production deployment or online lift.

| Project | What it does | What the evaluation found |
| --- | --- | --- |
| [DiscoveryLab](DiscoveryLab/) | Ranks movies from rating history with popularity, collaborative filtering, and re-ranking. | [Rolling chronological experiments](DiscoveryLab/ROLLING_RESULTS.md) and the [fresh holdout](DiscoveryLab/FRESH_HOLDOUT_RESULTS.md) show why strong popularity baselines and uncertainty matter. |
| [IntentSearch](IntentSearch/) | Retrieves products with BM25 and semantic models, then reranks candidates. | On a [held-out test set of 500 Amazon ESCI queries](IntentSearch/REAL_ESCI.md), the linear reranker improved judged NDCG@10 from 0.6953 to 0.7211 versus BM25. |
| [FeedbackLab](FeedbackLab/) | Compares off-policy estimators using simulation and randomized logged feedback. | On the [Open Bandit Dataset holdout](FeedbackLab/REAL_OBD.md), the learned policy did not show enough evidence to replace uniform random. |

## Run locally

Use Python 3.11. From the root of the checkout:

```sh
python3.11 -m venv .venv-ml
.venv-ml/bin/python -m pip install -r requirements.txt
./run.sh demo --quick
./run.sh test
./run.sh serve
```

The quick demo generates synthetic inputs and artifacts in the checkout. The server runs on localhost. See each project's notes for real-data reproduction, dataset sources, additional dependencies, and evaluation limits. Raw data, trained models, and personal files are not included.
