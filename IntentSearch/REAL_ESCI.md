# Real-data IntentSearch benchmark

The original synthetic demo is retained for integration and price-filter demonstrations.
The portfolio result now uses the official [Amazon ESCI Shopping Queries Dataset](https://github.com/amazon-science/esci-data), Task 1 (small_version=1), US English.

## Reproduce

From the workspace root, create a separate Python 3.11 environment:

```sh
python3.11 -m venv .venv-esci
.venv-esci/bin/python -m pip install -r IntentSearch/requirements-esci.txt
mkdir -p IntentSearch/data/raw/esci
curl -fL https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_examples.parquet -o IntentSearch/data/raw/esci/examples.parquet
curl -fL https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_products.parquet -o IntentSearch/data/raw/esci/products.parquet
.venv-esci/bin/python -m IntentSearch.esci_benchmark
.venv-esci/bin/python -m IntentSearch.cross_encoder_benchmark
```

The local run used compatible dependencies in an isolated virtual environment; existing projects' environments were preserved. Frozen embedding models download public weights on the first run, then are saved locally. Artifacts use joblib; load only locally generated/trusted artifacts. Raw data, checkpoints and model artifacts are deliberately excluded from source control.

## Evaluation design

- Official train/test query splits; hashed normalized training queries reserve validation independently. Deduplicate normalized queries and preserve separate query groups.
- Sample 1,200 training, 300 validation, 500 test queries; 38,757 catalog products, 39,868 judgments. The catalog is their union, not a full Amazon inventory. No use of test labels in supervised training or tuning.
- The compact supervised embedding encoder and ranker train on separate halves of the training query groups. Other product text can be indexed without relevance labels.
- BM25 whole text and title, character TF-IDF cosine, compact learned dense, frozen MiniLM semantic cosine, reciprocal-rank fusion, pairwise linear ranker, and LambdaMART alternatives.
- NDCG@10 on the supplied judged candidates uses E=1, S=0.1, C=0.01, I=0; not an exhaustive catalog relevance metric. Catalog retrieval instead measures known Exact candidate recall, known Exact Recall@10 and judged fraction. Unknown products are not assumed irrelevant.
- Validation selects the ranker by judged NDCG and retrieval budget by the smallest budget preserving at least 95% of the best measured candidate recall. The cross-encoder experiment chooses its blend on validation only, requiring no reduction in validation known Exact Recall@10. Held-out queries are evaluated without selecting by test results.
- The external pretrained models are frozen and possible overlap with public ESCI during pretraining cannot be ruled out. The reported system is an offline research sample, not a production search engine. ESCI has no price field; price filtering is not evaluated on real ESCI.

## Use the selected local model

```sh
.venv-esci/bin/python -m IntentSearch.search_esci "wireless headphones"
.venv-esci/bin/python -m IntentSearch.search_esci --serve
# Open http://127.0.0.1:8766 in a browser
```

The CLI and local API use the validated model and catalog, not the synthetic demo. The browser app is optional, no paid service required.

See `outputs/esci_v1/REPORT.md`, `metrics.json`, `validation_selection.json`, `validation_per_query.csv`, `test_per_query.csv`, `cross_metrics.json`, `split_manifest.json`, and `audit.json`. Exact input hashes and the source hash are preserved in metrics.json. The first-stage result is copied below; the final cross-encoder decision is documented separately.
# IntentSearch real ESCI evaluation

Official Amazon Shopping Queries Task 1, US English. Query-level splits; bounded sample and judged-product union catalog. NDCG@10 uses direct ESCI gains 1, .1, .01, 0; excludes zero-gain queries.

{'source': 'amazon-science/esci-data official parquet; Task 1 small_version==1, locale us', 'scope': 'judged union of selected query groups', 'counts': {'train': 1200, 'validation': 300, 'test': 500}, 'products': 38757, 'judgments': {'train': 24062, 'validation': 5699, 'test': 10107}, 'labels': {'E': 17140, 'S': 14258, 'I': 6726, 'C': 1744}}

Frozen validation choice: **['linear', 'hybrid', 200]**.

| Method | Validation judged NDCG@10 | Test judged NDCG@10 | Paired improvement vs BM25 (95% interval) |
|---|---:|---:|---|
| linear | 0.7299 | 0.7211 | +0.0258 [+0.0103, +0.0416] |
| lambdamart_7 | 0.7267 | 0.7170 | +0.0217 [+0.0075, +0.0366] |
| lambdamart_15 | 0.7256 | 0.7116 | +0.0163 [+0.0005, +0.0317] |
| hybrid | 0.7111 | 0.7100 | +0.0147 [-0.0007, +0.0296] |
| pretrained | 0.7067 | 0.7057 | +0.0104 [-0.0083, +0.0297] |
| lambdamart_31 | 0.7185 | 0.7037 | +0.0084 [-0.0072, +0.0241] |
| char | 0.7103 | 0.6959 | +0.0006 [-0.0155, +0.0156] |
| bm25_all | 0.7096 | 0.6953 | +0.0000 [+0.0000, +0.0000] |
| bm25_title | 0.6937 | 0.6883 | -0.0069 [-0.0198, +0.0053] |
| trained_dense | 0.6094 | 0.6013 | -0.0940 [-0.1160, -0.0712] |

## Catalog retrieval (known Exact products, not exhaustive ground truth)

| Method | Budget | Candidate recall | Recall@10 | Judged fraction@10 |
|---|---:|---:|---:|---:|
| bm25_all | 200 | 0.7999 | 0.4285 | 0.5712 |
| bm25_title | 200 | 0.7535 | 0.3967 | 0.5386 |
| char | 200 | 0.8000 | 0.3911 | 0.5160 |
| hybrid | 200 | 0.8508 | 0.4356 | 0.5876 |
| pretrained | 200 | 0.8122 | 0.4040 | 0.5402 |
| selected_pipeline | 200 | 0.8508 | 0.4459 | 0.5730 |
| trained_dense | 200 | 0.0563 | 0.0124 | 0.0150 |

No price fields in ESCI; no price-filter or production claims. Unjudged catalog products stay unknown. Train/validation/test judgments are disjoint by normalized query. The compact encoder and ranker train on disjoint halves of training. Pretrained model is a frozen external representation; possible pretraining overlap cannot be ruled out. Test evaluated after freezing selection. See metrics.json, split_manifest.json, and per-query CSVs.

## Final cross-encoder comparison and model choice

Both stages use the same frozen query split. The 200-candidate hybrid retriever is unchanged. The quality configuration combines equal reciprocal-rank contributions from the trained linear ranker and frozen MS MARCO MiniLM-L6-v2 cross-encoder; the 0.5 weight was selected on validation, not test.

| Configuration | Validation judged NDCG@10 | Test judged NDCG@10 | Test known Exact Recall@10 |
|---|---:|---:|---:|
| BM25 | 0.7096 | 0.6953 | 0.4285 |
| Hybrid + linear ranker (fast) | 0.7299 | 0.7211 | 0.4459 |
| Hybrid + cross-encoder alone | 0.7341 | 0.7133 | 0.4857 |
| Hybrid + 50:50 rank fusion (quality) | 0.7401 | 0.7223 | 0.4911 |

The 50:50 fusion improves judged NDCG over BM25 by +0.0270 [+0.0128, +0.0419], but the additional judged-NDCG gain over the linear ranker is only +0.0012 [-0.0074, +0.0099]; this interval includes zero. Its stronger evidence is known Exact Recall@10 over the linear ranker: +0.0452 [+0.0302, +0.0600]; versus BM25: +0.0625 [+0.0390, +0.0858]. Candidate recall@200 is 0.8508 for both hybrid configurations, versus 0.7999 for BM25. The cross-encoder does not retrieve additional products; it moves more known Exact candidates into the first ten.

**Decision:** use the 50:50 quality ranking by default and retain the fast linear-only configuration for latency-sensitive serving. The cross-encoder adds roughly 245 ms median batch scoring time on the local Mac GPU for the evaluated candidate sets. Five-query local end-to-end smoke checks measured median 59 ms fast and 422 ms quality (small sample including one cold request; not a production latency benchmark). Both returned ten unique finite-scored results and the localhost HTTP check passed. Use `--fast` to select the lower-latency option.

All 2,000 normalized query strings were disjoint; 500 test query IDs matched the manifest. Full per-query records and bootstrap intervals are stored locally, including `final_checks.json`. The corpus is a bounded judged-union sample and these are offline metrics, not purchase/revenue gains. No price-filter results are reported on real ESCI.
