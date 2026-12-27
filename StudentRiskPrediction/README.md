# Student Risk Prediction

Can the first five weeks of course activity help identify enrollments that will end in failure or withdrawal? This project compares five classifiers on the Open University Learning Analytics Dataset (OULAD) and quantifies how the decision threshold affects both recall and the number of alerts.

## What changed at the lower threshold?

The selected CatBoost model achieved **0.799 ROC AUC** and **0.774 average precision** on 5,445 held-out enrollments. Of these, 2,369 ultimately ended in failure or withdrawal. The model produced one set of scores for both decision rules.

| Decision rule | Precision | Recall | F1 | Alerts | True positives | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default cutoff of 0.50 | 72.8% | 61.0% | 0.664 | 1,986 | 1,446 | 540 |
| Development F1 optimum of 0.35 | 62.5% | 78.5% | 0.696 | 2,973 | 1,859 | 1,114 |

The lower cutoff caught 413 additional cases and generated 574 additional false positives. A team offering outreach would need capacity for 987 more alerts. F1 alone cannot determine whether that tradeoff is worthwhile. This retrospective experiment does not measure whether outreach improves outcomes.

[Reference metrics](reference_metrics.json) include development scores, the tuning shortlist, calibration comparisons and both holdout results.

## Study design

1. **Define the cohort.** Keep enrollments registered on or before day 35 and still active at the end of that day. The unit is a student enrolled in a particular module and course presentation. The cohort contains 27,222 enrollments.
2. **Construct features.** Join course information, registration history and learner characteristics. Aggregate click activity from day 0 through day 35, counting distinct days and resources across CSV chunks. Include assessments only if due and submitted by the cutoff. The target is a final result of Fail or Withdrawn.
3. **Reserve the test set.** Split enrollments 80/20 with stratification and seed 42. Exclude student ID, presentation code and the outcome from model inputs. Keep module code.
4. **Select a model.** Compare logistic regression, random forest, histogram gradient boosting, a neural network and CatBoost against a constant-prior baseline. Use shuffled three-fold cross-validation on 21,777 development rows. Rank candidates by mean average precision (labeled PR-AUC in the reports), then tune the two strongest families.
5. **Choose the decision rule.** Compare raw and sigmoid-calibrated probabilities by out-of-fold Brier score. Raw CatBoost probabilities won. Maximize development out-of-fold F1 over cutoffs from 0.10 to 0.90 in steps of 0.005, resolving ties in favor of the lower cutoff. Refit on all development rows and score the held-out rows.

## Reproduce the analysis

Use Python 3.12. The pinned packages match the environment used to replay the selected model.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
~~~

Download and extract the [Open University Learning Analytics Dataset](https://analyse.kmi.open.ac.uk/open_dataset) into `data/oulad/`. The script expects `courses.csv`, `studentInfo.csv`, `studentRegistration.csv`, `studentVle.csv`, `assessments.csv` and `studentAssessment.csv` directly in that directory.

~~~bash
# Replay the selected CatBoost settings and re-estimate the cutoff from scratch.
python train.py

# Repeat candidate comparison, parameter search and calibration selection.
python train.py --full --jobs 2
~~~

Pass `--data /path/to/extracted/csvs` to use another directory. Both modes construct features in memory and print aggregate JSON. The default run replicates the chosen configuration while the full run also repeats model selection. The synthetic tests need no OULAD files.

- [features.py](features.py) checks joins, defines the cohort and computes enrollment-level features.
- [train.py](train.py) handles splitting, model selection, calibration, threshold tuning and evaluation.
- [test_project.py](test_project.py) exercises cutoff boundaries, deduplication, feature exclusions and decision rules.

## Interpretation and limitations

- The random split is by enrollment. **803 students occur in both partitions.** A student-grouped split and a later-term evaluation would address different generalization questions.
- Scores come from work submitted by day 35. OULAD lacks grade release timestamps, so some scores may have become visible later. Prior course completion dates also rely on approximate presentation start dates.
- The benchmark includes demographic variables. Before considering any intervention, evaluate subgroup performance, review feature suitability and compare models without sensitive attributes. No individual predictions, learner records or trained models are included here.

## Data credit

Kuzilek, J., Hlosta, M. & Zdrahal, Z. (2017). [Open University Learning Analytics dataset](https://doi.org/10.1038/sdata.2017.171). *Scientific Data*, 4, 170171. The Open University distributes OULAD under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
