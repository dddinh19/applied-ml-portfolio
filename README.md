# Applied ML portfolio

Six independent projects cover photovoltaic characterization, causal explanations, recommendation, product search, student outcomes and offline policy evaluation. Each repository includes the methods, evidence and limitations of its experiment.

## Device characterization and explainable AI

| Project | Question | Evidence |
| --- | --- | --- |
| [SolarLab](https://github.com/dddinh19/SolarLab) | How did perovskite solar cell performance change with outdoor aging? | [35 J–V scans](https://github.com/dddinh19/SolarLab#findings-from-the-bundled-measurements) show a 21.2% decrease in forward peak power density for one cell. Its fitted series resistance stayed near 2.2 Ω·cm². |
| [CausalCounterfactuals](https://github.com/dddinh19/CausalCounterfactuals) | How can estimated feature relationships guide counterfactual explanations? | The [Applied Intelligence paper](https://doi.org/10.1007/s10489-025-06945-w) and [Adult example](https://github.com/dddinh19/CausalCounterfactuals/blob/main/source/main.py) combine DirectLiNGAM and a variational autoencoder with DiCE. |

## Search, recommendation and prediction

| Project | Question | Evidence |
| --- | --- | --- |
| [DiscoveryLab](https://github.com/dddinh19/DiscoveryLab) | Does personalization outperform time-decayed popularity? | The personalized ranker improved observed NDCG@10 by 0.0225 for returning users in the [MovieLens holdout](https://github.com/dddinh19/DiscoveryLab/blob/main/DiscoveryLab/FRESH_HOLDOUT_RESULTS.md). The confidence interval included zero. |
| [IntentSearch](https://github.com/dddinh19/IntentSearch) | How much does reranking improve product search? | For [500 held-out Amazon ESCI queries](https://github.com/dddinh19/IntentSearch/blob/main/IntentSearch/REAL_ESCI.md), judged NDCG@10 rose from 0.6953 with BM25 to 0.7211 with hybrid retrieval and linear reranking. |
| [Student Risk Prediction](https://github.com/dddinh19/StudentRiskPrediction) | How does an early outreach threshold affect the alert workload? | On [5,445 held-out enrollments](https://github.com/dddinh19/StudentRiskPrediction/blob/main/reference_metrics.json), lowering the threshold raised recall from 61.0% to 78.5% and added 574 false positives. |
| [FeedbackLab](https://github.com/dddinh19/FeedbackLab) | Does logged feedback justify advancing a learned recommendation policy? | The [Open Bandit Dataset study](https://github.com/dddinh19/FeedbackLab/blob/main/FeedbackLab/REAL_OBD.md) found insufficient evidence to replace the uniform policy. |

## Earlier project versions

The directories below preserve the original combined checkout and links in earlier résumés. Use the independent repositories above for the latest setup instructions, tests and demos.

[Original setup guide](https://github.com/dddinh19/applied-ml-portfolio/blob/058b0d231cfe8ad2a3131b03924f5ab407b89ceb/README.md#run-locally) · [SolarLab](SolarLab/) · [DiscoveryLab](DiscoveryLab/) · [IntentSearch](IntentSearch/) · [Student Risk Prediction](StudentRiskPrediction/) · [FeedbackLab](FeedbackLab/)
