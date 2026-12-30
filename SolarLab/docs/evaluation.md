# Screening evaluation

## Which scans stand out?

Sort `scans.csv` by decreasing `anomaly_score` **within each scan direction**.
This score describes isolation from nearby scans in the current batch. It
cannot identify a defect and never changes a screening decision.

The four inputs are open-circuit voltage (`Voc_V`), short-circuit current
density (`Jsc_mA_cm2`), fill factor (`FF`, a fraction) and voltage at peak
measured power (`Vmp_V`). For each direction, subtract each feature's median
and divide by its interquartile range. If that range is zero, use the full
range. Constant features contribute zero. The score is the mean Euclidean
distance to the three nearest **other** scans in those coordinates.

A missing score means the scan failed, lacks a finite feature, or has fewer
than three eligible peers in its direction. Repeated measurements of the
same device can be neighbors. The score changes with batch composition, so
it cannot measure degradation over time or support a fixed acceptance limit.

## Do review decisions agree with independent labels?

Prepare a CSV with one row per independently assessed scan. Its header is

```csv
cell_id,meas_time,scan,needs_review
```

Use the exact device identifier, ISO date (YYYY-MM-DD) and FOR or REV.
Set `needs_review` to 1 for a scan that required inspection and 0 for one
that could pass. Omit unassessed scans. Repeated keys and nonbinary labels
are rejected. Use independent judgments recorded without the pipeline's
predictions. The bundled electrical data contain no such reference labels.

Run from the project directory with the chosen label file. The example
values charge one cost unit for an unnecessary inspection and ten for a
missed inspection. Choose costs that reflect the actual review process.

```sh
.venv/bin/python -m solarlab --labels labels.csv --fp-cost 1 --fn-cost 10 --output reports-labelled
```

The `evaluation` object in `reports-labelled/summary.json` gives this audit.

| Key | Meaning |
|---|---|
| `n_scans` | All rows in the decision table. Records rejected before analysis are outside this table. |
| `n_labels` | All reference rows |
| `n_evaluated` | PASS or REVIEW with a matching reference |
| `n_unlabelled` | PASS or REVIEW without a matching reference |
| `n_excluded_fail` | All FAIL rows, where the measurements were unusable |
| `n_labelled_fail` | Subset of FAIL rows with reference labels |
| `n_labels_missing_scan` | Reference rows without a matching decision |

Each evaluated row contributes to one confusion count.

| Decision | Needs inspection (1) | Could pass (0) |
|---|---:|---:|
| REVIEW | tp | fp |
| PASS | fn | tn |

Precision is tp / (tp + fp), recall is tp / (tp + fn), and specificity
is tn / (tn + fp). F1 is 2tp / (2tp + fp + fn), and accuracy is
(tp + tn) / n_evaluated. Rates are fractions. Total cost equals
`fp × false_positive_cost + fn × false_negative_cost`. Cost per evaluated scan
divides this sum by `n_evaluated`. Both costs default to 1 per mistake.
Undefined rates and costs for an empty evaluation are JSON null.

Select review thresholds on separate development data before running the
final evaluation. Avoid splitting repeated scans from the same device across
development and held-out sets when estimating generalization to new devices.
