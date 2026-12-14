# IntentSearch — lexical, dense, hybrid, and learned ranking

> **Real-data update (December 5, 2026):** The official Amazon ESCI benchmark, improved retrieval/ranking models, and local real-data search interface are now implemented. See [REAL_ESCI.md](REAL_ESCI.md) for reproducible results and instructions. The original synthetic demo below is preserved as an integration demonstration, not the main evaluation.

A working product-search system with an inverted BM25 index, a supervised query/document dual encoder, reciprocal-rank fusion, a trained pairwise reranker, and structured price constraints.

## Run

```sh
./run.sh search demo
./run.sh search search 'wireless headphones under $150'
./run.sh search search "camera X63" --method bm25
./run.sh search search "comfortable running shoes" --method dense
```

Commands run from the workspace root. Models and reports are stored in `IntentSearch/outputs/demo/`.

## Training and retrieval

The query and document towers mean-pool learned token embeddings and normalize the result. Training contrasts Exact (or Substitute fallback) examples with judged Complement/Irrelevant negatives. It is a trained dense semantic baseline, not a pretrained transformer.

BM25 uses inverted postings. Hybrid search fuses the top 200 lexical and dense lists with reciprocal-rank constant 60; zero-score lexical nonmatches do not receive lexical votes. Exact vector scanning is used for dense retrieval.

The reranker learns pairwise preferences from training query groups using BM25 score, dense similarity, fusion score, token overlap, and model-number agreement. Its loss is RankNet weighted by differences in gains and ideal-rank discounts. It is not LambdaMART or a cross-encoder.

Validation chooses the smallest reranking budget retaining at least 95% of the best known-Exact candidate recall. The test split is evaluated after that decision.

## Real ESCI

Use the official [Amazon Shopping Queries dataset](https://github.com/amazon-science/esci-data). CSV is supported directly; native Parquet requires a compatible optional PyArrow.

```sh
./run.sh search run \
  --products IntentSearch/data/raw/esci/products.csv \
  --examples IntentSearch/data/raw/esci/examples.csv \
  --locale us --max-queries 500 --epochs 30 \
  --output IntentSearch/outputs/esci_first_run
```

Products require `product_id,product_locale,product_title`; optional text fields include description, bullet points, brand, and color. Examples require `query_id,query,product_id,product_locale,esci_label,split`. Prices are optional structured numeric values.

The loader joins within a selected locale, rejects duplicate catalog keys and conflicting judgments, preserves test queries, removes normalized query overlap from earlier splits, and derives validation from training by a deterministic normalized-query hash when no validation split is supplied.

`--max-queries` keeps whole query groups per split and restricts the catalog to their judged-product union. Reports label this corpus scope explicitly; do not call it a full original-catalog benchmark. Omit the flag for the supplied locale catalog, subject to local memory/runtime limits.

## Metrics that stay separate

**Judged-set ranking:** score all judged products for a query and compute linear-gain NDCG with E=1, S=0.1, C=0.01, I=0.

**Catalog retrieval:** retrieve from the configured catalog; measure recall of known Exact products and the judged fraction of results. Unjudged products remain unknown. No all-unjudged-as-irrelevant NDCG leaderboard is reported.

Reports count undefined-metric queries, split failures into retrieval misses versus ranking misses, preserve query-level results and slices, and report paired bootstrap deltas versus BM25.

## Price constraints and updates

Queries such as “under $150” apply a strict structured-price ceiling. Unknown prices are excluded and counted; the system does not invent ESCI prices or infer them from arbitrary text.

Rebuild into a new output directory after changing catalog text or training data, then restart the server with `--search PATH`. Saved models include vocabulary, learned embeddings, ranker weights, schema metadata, and a checksum. Exact scans and a Python index are a local baseline, not demonstrated production-scale search.

The optional generative RAG extension from the original roadmap is not part of the core implementation. Search results expose product IDs for downstream evidence references.

See [the measured report](outputs/demo/REPORT.md); the bundled results use synthetic product families, not Amazon data.
