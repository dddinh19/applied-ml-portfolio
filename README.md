# Applied ML Portfolio

Five Python projects on photovoltaic characterization, student risk prediction, recommendation, product search and policy evaluation. All results come from offline experiments.

| Project | What it does | What the evaluation found |
| --- | --- | --- |
| [SolarLab](SolarLab/) | Analyzes perovskite J–V data, fits a single-diode model and screens measurement anomalies. | Across 35 scans, [the analysis](SolarLab/#findings-from-the-bundled-measurements) showed a 21.2% drop in forward peak power density for one cell despite nearly unchanged fitted series resistance. |
| [DiscoveryLab](DiscoveryLab/) | Ranks movies from rating history with popularity, collaborative filtering, and re-ranking. | [Rolling chronological experiments](DiscoveryLab/ROLLING_RESULTS.md) and the [fresh holdout](DiscoveryLab/FRESH_HOLDOUT_RESULTS.md) show why strong popularity baselines and uncertainty matter. |
| [IntentSearch](IntentSearch/) | Retrieves products with BM25 and semantic models, then reranks candidates. | On a [held-out test set of 500 Amazon ESCI queries](IntentSearch/REAL_ESCI.md), the linear reranker improved judged NDCG@10 from 0.6953 to 0.7211 versus BM25. |
| [Student Risk Prediction](StudentRiskPrediction/) | Predicts course failure or withdrawal from the first 35 days of activity in the Open University Learning Analytics Dataset. | CatBoost achieved [0.799 ROC AUC on 5,445 held-out enrollments](StudentRiskPrediction/reference_metrics.json). Lowering the threshold from 0.50 to 0.35 raised recall from 61.0% to 78.5% and reduced precision from 72.8% to 62.5%. |
| [FeedbackLab](FeedbackLab/) | Compares off-policy estimators using simulation and randomized logged feedback. | On the [Open Bandit Dataset holdout](FeedbackLab/REAL_OBD.md), the learned policy did not show enough evidence to replace uniform random. |

## Run locally

**SolarLab** uses its own Python 3.11 environment. See [setup and sample results](SolarLab/#reproduce-the-analysis) for an offline dashboard and reproducible tests.

**Student Risk Prediction** uses a separate Python 3.12 environment. Follow the [setup and reproduction instructions](StudentRiskPrediction/#reproduce-the-analysis) to run the tests, replay the selected model or repeat the full model comparison.

**DiscoveryLab, IntentSearch and FeedbackLab** use Python 3.11. Run these commands from the root of the checkout.

```sh
python3.11 -m venv .venv-ml
.venv-ml/bin/python -m pip install -r requirements.txt
./run.sh demo --quick
./run.sh test
./run.sh serve
```

The quick demo generates synthetic inputs and artifacts in the checkout. The server runs on localhost. See each project's notes for real-data reproduction, dataset sources, additional dependencies, and evaluation limits. SolarLab includes its public CC0 measurement file. The other projects provide data preparation instructions.
