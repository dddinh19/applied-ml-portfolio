"""Build enrollment features from course records, click logs and assessment submissions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd


COURSE_KEY = ["code_module", "code_presentation"]
ENROLLMENT_KEY = [*COURSE_KEY, "id_student"]
DEFAULT_CUTOFF_DAY = 35

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_DATA_DIR = PROJECT_ROOT / "data" / "oulad"
TABLE_FILES = {
    "courses": "courses.csv",
    "studentInfo": "studentInfo.csv",
    "studentRegistration": "studentRegistration.csv",
    "assessments": "assessments.csv",
    "studentAssessment": "studentAssessment.csv",
}

FINAL_COLUMNS = [
    "code_module",
    "code_presentation",
    "id_student",
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "num_of_prev_attempts",
    "studied_credits",
    "disability",
    "date_registration",
    "module_presentation_length",
    "prior_enrollment_count",
    "prior_success_rate",
    "total_clicks_day35",
    "active_days_day35",
    "unique_resources_day35",
    "last_activity_day_day35",
    "assessments_due_day35",
    "assessment_submission_rate_day35",
    "late_assessments_day35",
    "mean_assessment_score_day35",
    "at_risk",
]


def load_raw_tables(
    raw_data_dir: Path = DEFAULT_RAW_DATA_DIR,
) -> dict[str, pd.DataFrame]:
    """Load the five OULAD tables that fit comfortably in memory."""
    raw_data_dir = Path(raw_data_dir)
    tables = {}
    for table_name, filename in TABLE_FILES.items():
        path = raw_data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing raw table: {path}")
        tables[table_name] = pd.read_csv(path, na_values=["?"])
    return tables


def _require_columns(
    table: pd.DataFrame,
    required_columns: Iterable[str],
    table_name: str,
) -> None:
    missing = set(required_columns).difference(table.columns)
    if missing:
        raise ValueError(f"{table_name} is missing columns: {sorted(missing)}")


def _complete_unique_key(table: pd.DataFrame, key: list[str]) -> bool:
    return not table[key].isna().any(axis=1).any() and not table.duplicated(key).any()


def _child_keys_are_covered(
    child: pd.DataFrame,
    parent: pd.DataFrame,
    key: list[str],
) -> bool:
    comparison = child[key].drop_duplicates().merge(
        parent[key].drop_duplicates(),
        on=key,
        how="left",
        indicator=True,
    )
    return comparison["_merge"].eq("both").all()


def source_contract_checks(
    tables: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Check only assumptions required to construct the chosen modeling table."""
    courses = tables["courses"]
    student_info = tables["studentInfo"]
    registration = tables["studentRegistration"]
    assessments = tables["assessments"]
    student_assessment = tables["studentAssessment"]

    _require_columns(courses, [*COURSE_KEY, "module_presentation_length"], "courses")
    _require_columns(
        student_info,
        [*ENROLLMENT_KEY, "final_result"],
        "studentInfo",
    )
    _require_columns(
        registration,
        [*ENROLLMENT_KEY, "date_registration", "date_unregistration"],
        "studentRegistration",
    )
    _require_columns(assessments, [*COURSE_KEY, "id_assessment", "date"], "assessments")
    _require_columns(
        student_assessment,
        ["id_assessment", "id_student", "date_submitted", "score"],
        "studentAssessment",
    )

    registration_match = (
        student_info[ENROLLMENT_KEY]
        .merge(
            registration[ENROLLMENT_KEY],
            on=ENROLLMENT_KEY,
            how="outer",
            indicator=True,
        )["_merge"]
        .eq("both")
        .all()
    )

    expected_results = {"Distinction", "Pass", "Fail", "Withdrawn"}
    observed_results = set(student_info["final_result"].dropna().unique())

    return pd.DataFrame(
        [
            {
                "required outcome": "one course record can be attached to each enrollment",
                "check": "course key is complete/unique and covers studentInfo",
                "passed": _complete_unique_key(courses, COURSE_KEY)
                and _child_keys_are_covered(student_info, courses, COURSE_KEY),
            },
            {
                "required outcome": "one source row represents one enrollment",
                "check": "studentInfo enrollment key is complete and unique",
                "passed": _complete_unique_key(student_info, ENROLLMENT_KEY),
            },
            {
                "required outcome": "registration can be attached without changing the grain",
                "check": "registration key is complete/unique and matches studentInfo",
                "passed": _complete_unique_key(registration, ENROLLMENT_KEY)
                and registration_match,
            },
            {
                "required outcome": "each submission can be assigned to a course presentation",
                "check": "assessment ID is complete/unique and covers submissions",
                "passed": _complete_unique_key(assessments, ["id_assessment"])
                and _child_keys_are_covered(
                    student_assessment,
                    assessments,
                    ["id_assessment"],
                ),
            },
            {
                "required outcome": "a submission is counted once for one student assessment",
                "check": "student-assessment key is complete and unique",
                "passed": _complete_unique_key(
                    student_assessment,
                    ["id_assessment", "id_student"],
                ),
            },
            {
                "required outcome": "the four outcomes can be mapped to a binary target",
                "check": "final_result contains the documented labels",
                "passed": observed_results == expected_results and student_info["final_result"].notna().all(),
            },
        ]
    )


def validate_source_contract(tables: Mapping[str, pd.DataFrame]) -> None:
    checks = source_contract_checks(tables)
    failed = checks.loc[~checks["passed"], "check"].tolist()
    if failed:
        raise ValueError(f"Source contract failed: {failed}")


def _merged_enrollment_records(
    tables: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    records = tables["studentInfo"].merge(
        tables["studentRegistration"],
        on=ENROLLMENT_KEY,
        how="inner",
        validate="one_to_one",
    )
    return records.merge(
        tables["courses"],
        on=COURSE_KEY,
        how="left",
        validate="many_to_one",
    )


def build_static_cohort(
    tables: Mapping[str, pd.DataFrame],
    cutoff_day: int = DEFAULT_CUTOFF_DAY,
) -> pd.DataFrame:
    records = _merged_enrollment_records(tables)
    registered = records["date_registration"].notna() & records[
        "date_registration"
    ].le(cutoff_day)
    active = records["date_unregistration"].isna() | records[
        "date_unregistration"
    ].gt(cutoff_day)

    cohort = records.loc[registered & active].copy()
    cohort["at_risk"] = cohort["final_result"].isin(["Fail", "Withdrawn"]).astype("int8")

    static_columns = [
        *ENROLLMENT_KEY,
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability",
        "date_registration",
        "module_presentation_length",
        "at_risk",
    ]
    cohort = cohort[static_columns].sort_values(ENROLLMENT_KEY).reset_index(drop=True)
    cohort["date_registration"] = cohort["date_registration"].astype("int64")

    if cohort.duplicated(ENROLLMENT_KEY).any():
        raise ValueError("Static cohort does not have one row per enrollment.")
    if cohort["module_presentation_length"].isna().any():
        raise ValueError("At least one enrollment has no matching course length.")
    return cohort


def _nominal_presentation_start(code: str) -> pd.Timestamp:
    year = int(code[:4])
    month = 2 if code.endswith("B") else 10
    return pd.Timestamp(year=year, month=month, day=1)


def build_history_features(
    tables: Mapping[str, pd.DataFrame],
    cohort: pd.DataFrame,
    cutoff_day: int = DEFAULT_CUTOFF_DAY,
) -> pd.DataFrame:
    courses = tables["courses"].copy()
    student_info = tables["studentInfo"]

    courses["presentation_start"] = courses["code_presentation"].map(
        _nominal_presentation_start
    )
    courses["presentation_end"] = courses["presentation_start"] + pd.to_timedelta(
        courses["module_presentation_length"],
        unit="D",
    )

    current = cohort[ENROLLMENT_KEY].merge(
        courses[[*COURSE_KEY, "presentation_start"]],
        on=COURSE_KEY,
        how="left",
        validate="many_to_one",
    )
    current["snapshot_date"] = current["presentation_start"] + pd.to_timedelta(
        cutoff_day,
        unit="D",
    )

    past = student_info[[*ENROLLMENT_KEY, "final_result"]].merge(
        courses[[*COURSE_KEY, "presentation_start", "presentation_end"]],
        on=COURSE_KEY,
        how="left",
        validate="many_to_one",
    )
    pairs = current.merge(past, on="id_student", suffixes=("_current", "_past"))
    current_key = ["code_module_current", "code_presentation_current", "id_student"]

    prior = pairs.loc[
        pairs["presentation_start_past"].lt(pairs["presentation_start_current"])
    ]
    prior_count = (
        prior.groupby(current_key)
        .size()
        .rename("prior_enrollment_count")
        .reset_index()
        .rename(
            columns={
                "code_module_current": "code_module",
                "code_presentation_current": "code_presentation",
            }
        )
    )

    completed = pairs.loc[pairs["presentation_end"].lt(pairs["snapshot_date"])].copy()
    completed["prior_success"] = completed["final_result"].isin(
        ["Pass", "Distinction"]
    )
    prior_success = (
        completed.groupby(current_key)["prior_success"]
        .mean()
        .rename("prior_success_rate")
        .reset_index()
        .rename(
            columns={
                "code_module_current": "code_module",
                "code_presentation_current": "code_presentation",
            }
        )
    )

    history = (
        cohort[ENROLLMENT_KEY]
        .merge(prior_count, on=ENROLLMENT_KEY, how="left", validate="one_to_one")
        .merge(prior_success, on=ENROLLMENT_KEY, how="left", validate="one_to_one")
    )
    history["prior_enrollment_count"] = history["prior_enrollment_count"].fillna(0).astype("int64")
    history["prior_success_rate"] = history["prior_success_rate"].fillna(0.0)
    return history


def build_vle_features(
    cohort: pd.DataFrame,
    student_vle_path: Path,
    cutoff_day: int = DEFAULT_CUTOFF_DAY,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    cohort_keys = cohort[ENROLLMENT_KEY]
    required_columns = [*ENROLLMENT_KEY, "id_site", "date", "sum_click"]
    click_parts = []
    day_parts = []
    resource_parts = []

    for chunk in pd.read_csv(student_vle_path, usecols=required_columns, chunksize=chunksize):
        if chunk[required_columns].isna().any().any():
            raise ValueError("studentVle contains a missing aggregation key or value.")
        if not pd.api.types.is_numeric_dtype(chunk["sum_click"]):
            raise ValueError("studentVle.sum_click must be numeric.")

        window = chunk.loc[chunk["date"].between(0, cutoff_day)]
        window = window.merge(
            cohort_keys,
            on=ENROLLMENT_KEY,
            how="inner",
            validate="many_to_one",
        )
        click_parts.append(
            window.groupby(ENROLLMENT_KEY, as_index=False).agg(
                total_clicks_day35=("sum_click", "sum"),
                last_activity_day_day35=("date", "max"),
            )
        )
        day_parts.append(window[[*ENROLLMENT_KEY, "date"]].drop_duplicates())
        resource_parts.append(window[[*ENROLLMENT_KEY, "id_site"]].drop_duplicates())

    click_features = (
        pd.concat(click_parts, ignore_index=True)
        .groupby(ENROLLMENT_KEY, as_index=False)
        .agg(
            total_clicks_day35=("total_clicks_day35", "sum"),
            last_activity_day_day35=("last_activity_day_day35", "max"),
        )
    )
    active_days = (
        pd.concat(day_parts, ignore_index=True)
        .drop_duplicates([*ENROLLMENT_KEY, "date"])
        .groupby(ENROLLMENT_KEY)
        .size()
        .rename("active_days_day35")
        .reset_index()
    )
    unique_resources = (
        pd.concat(resource_parts, ignore_index=True)
        .drop_duplicates([*ENROLLMENT_KEY, "id_site"])
        .groupby(ENROLLMENT_KEY)
        .size()
        .rename("unique_resources_day35")
        .reset_index()
    )

    features = (
        cohort_keys.merge(
            click_features,
            on=ENROLLMENT_KEY,
            how="left",
            validate="one_to_one",
        )
        .merge(active_days, on=ENROLLMENT_KEY, how="left", validate="one_to_one")
        .merge(
            unique_resources,
            on=ENROLLMENT_KEY,
            how="left",
            validate="one_to_one",
        )
    )
    count_columns = [
        "total_clicks_day35",
        "active_days_day35",
        "unique_resources_day35",
    ]
    features[count_columns] = features[count_columns].fillna(0).astype("int64")
    features["last_activity_day_day35"] = features[
        "last_activity_day_day35"
    ].fillna(-1).astype("int64")
    return features


def build_assessment_features(
    tables: Mapping[str, pd.DataFrame],
    cohort: pd.DataFrame,
    cutoff_day: int = DEFAULT_CUTOFF_DAY,
) -> pd.DataFrame:
    assessments = tables["assessments"]
    submissions = tables["studentAssessment"]

    assessment_records = submissions.merge(
        assessments,
        on="id_assessment",
        how="left",
        validate="many_to_one",
    ).merge(
        cohort[ENROLLMENT_KEY],
        on=ENROLLMENT_KEY,
        how="inner",
        validate="many_to_one",
    )

    due_assessments = assessments.loc[
        assessments["date"].notna() & assessments["date"].le(cutoff_day)
    ]
    due_by_presentation = (
        due_assessments.groupby(COURSE_KEY)
        .size()
        .rename("assessments_due_day35")
        .reset_index()
    )

    submitted_due = assessment_records.loc[
        assessment_records["date"].notna()
        & assessment_records["date"].le(cutoff_day)
        & assessment_records["date_submitted"].le(cutoff_day)
    ].copy()
    submitted = (
        submitted_due.groupby(ENROLLMENT_KEY)
        .size()
        .rename("assessments_submitted_day35")
        .reset_index()
    )
    late = (
        submitted_due.loc[submitted_due["date_submitted"].gt(submitted_due["date"])]
        .groupby(ENROLLMENT_KEY)
        .size()
        .rename("late_assessments_day35")
        .reset_index()
    )
    mean_score = (
        submitted_due.groupby(ENROLLMENT_KEY)["score"]
        .mean()
        .rename("mean_assessment_score_day35")
        .reset_index()
    )

    features = (
        cohort[ENROLLMENT_KEY]
        .merge(
            due_by_presentation,
            on=COURSE_KEY,
            how="left",
            validate="many_to_one",
        )
        .merge(submitted, on=ENROLLMENT_KEY, how="left", validate="one_to_one")
        .merge(late, on=ENROLLMENT_KEY, how="left", validate="one_to_one")
        .merge(mean_score, on=ENROLLMENT_KEY, how="left", validate="one_to_one")
    )
    count_columns = [
        "assessments_due_day35",
        "assessments_submitted_day35",
        "late_assessments_day35",
    ]
    features[count_columns] = features[count_columns].fillna(0).astype("int64")
    features["assessment_submission_rate_day35"] = np.where(
        features["assessments_due_day35"].gt(0),
        features["assessments_submitted_day35"] / features["assessments_due_day35"],
        0.0,
    )
    if not features["assessment_submission_rate_day35"].between(0, 1).all():
        raise ValueError("Assessment submission rate is outside [0, 1].")

    return features[
        [
            *ENROLLMENT_KEY,
            "assessments_due_day35",
            "assessment_submission_rate_day35",
            "late_assessments_day35",
            "mean_assessment_score_day35",
        ]
    ]


def build_modeling_table(
    raw_data_dir: Path = DEFAULT_RAW_DATA_DIR,
    cutoff_day: int = DEFAULT_CUTOFF_DAY,
) -> pd.DataFrame:
    """Build the complete one-row-per-enrollment modeling dataset."""
    if cutoff_day != DEFAULT_CUTOFF_DAY:
        raise ValueError(
            "This feature contract is fixed to day 35. Revisit the feature names "
            "and output contract before changing the cutoff."
        )
    raw_data_dir = Path(raw_data_dir)
    tables = load_raw_tables(raw_data_dir)
    validate_source_contract(tables)

    cohort = build_static_cohort(tables, cutoff_day)
    history = build_history_features(tables, cohort, cutoff_day)
    vle_features = build_vle_features(
        cohort,
        raw_data_dir / "studentVle.csv",
        cutoff_day,
    )
    assessment_features = build_assessment_features(tables, cohort, cutoff_day)

    modeling_table = (
        cohort.merge(history, on=ENROLLMENT_KEY, how="left", validate="one_to_one")
        .merge(vle_features, on=ENROLLMENT_KEY, how="left", validate="one_to_one")
        .merge(
            assessment_features,
            on=ENROLLMENT_KEY,
            how="left",
            validate="one_to_one",
        )
    )
    modeling_table["imd_band"] = modeling_table["imd_band"].fillna("Unknown")
    modeling_table["mean_assessment_score_day35"] = modeling_table[
        "mean_assessment_score_day35"
    ].fillna(0.0)
    modeling_table = modeling_table[FINAL_COLUMNS]

    if len(modeling_table) != len(cohort):
        raise ValueError("A feature join changed the cohort row count.")
    if modeling_table.duplicated(ENROLLMENT_KEY).any():
        raise ValueError("The final table contains duplicate enrollment keys.")
    if modeling_table.isna().any().any():
        raise ValueError("The final table contains missing model inputs.")
    if set(modeling_table["at_risk"].unique()) != {0, 1}:
        raise ValueError("The final target is not binary.")
    return modeling_table
