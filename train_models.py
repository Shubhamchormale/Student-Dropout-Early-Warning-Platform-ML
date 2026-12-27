"""
EduGuard AI — Training & Benchmarking Pipeline
Matches the exact schema of the student dropout dataset (df_clean).
Runs both:
  1. Full Model         (includes final_gpa)
  2. Early-Warning Mode (excludes final_gpa to avoid data leakage)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
SAMPLE_CSV_PATH = DATA_DIR / "students_sample.csv"
USER_CSV_PATH = DATA_DIR / "students.csv"
UPLOADED_CSV_PATH = DATA_DIR / "students_uploaded.csv"

NUM_COLS = [
    "age_at_enrollment",
    "international",
    "scholarship",
    "high_school_gpa",
    "admission_score",
    "attendance_pct",
    "study_hours_week",
    "part_time_job_hours",
    "lms_logins_week",
    "ai_tool_hours_week",
    "stress_index",
    "commute_km",
    "financial_aid_usd_k",
    "tuition_debt",
    "final_gpa",
]

CAT_COLS = ["gender", "program"]
TARGET_COL = "dropout"
ID_COL = "student_id"
ALL_FEATURE_COLS = NUM_COLS + CAT_COLS

FEATURE_LABELS = {
    "age_at_enrollment": "Age at Enrollment",
    "international": "International Student",
    "scholarship": "Scholarship",
    "high_school_gpa": "High School GPA",
    "admission_score": "Admission Score",
    "attendance_pct": "Attendance (%)",
    "study_hours_week": "Study Hours / Week",
    "part_time_job_hours": "Part-Time Job Hours",
    "lms_logins_week": "LMS Logins / Week",
    "ai_tool_hours_week": "AI Tool Hours / Week",
    "stress_index": "Stress Index",
    "commute_km": "Commute Distance (km)",
    "financial_aid_usd_k": "Financial Aid ($k)",
    "tuition_debt": "Tuition Debt",
    "final_gpa": "Final GPA",
    "gender": "Gender",
    "program": "Academic Program",
}

DEFAULT_PROGRAMS = [
    "Arts & Humanities",
    "Business",
    "Computer Science",
    "Education",
    "Engineering",
    "Law",
    "Natural Sciences",
]

DEFAULT_GENDERS = ["Female", "Male", "Other"]


def generate_calibrated_sample_data(n_rows: int = 8745, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic student dataset matching the exact schema, row count (8,745),
    and feature-to-dropout directions observed in the user's notebook.
    """
    rng = np.random.default_rng(seed)

    student_id = [f"S{i:05d}" for i in range(1, n_rows + 1)]
    age_at_enrollment = np.clip(rng.normal(19.6, 1.9, n_rows).round(), 17, 32).astype(int)
    gender = rng.choice(["Male", "Female", "Other"], size=n_rows, p=[0.49, 0.48, 0.03])
    international = rng.binomial(1, 0.14, n_rows)
    scholarship = rng.binomial(1, 0.28, n_rows)
    program = rng.choice(
        DEFAULT_PROGRAMS,
        size=n_rows,
        p=[0.11, 0.18, 0.20, 0.11, 0.18, 0.09, 0.13],
    )

    high_school_gpa = np.clip(rng.normal(3.12, 0.46, n_rows), 1.80, 4.00).round(2)
    admission_score = np.clip(
        rng.normal(52 + high_school_gpa * 6.5, 9.5, n_rows).round(), 40, 100
    ).astype(int)
    attendance_pct = np.clip(rng.normal(81.5, 10.5, n_rows), 38.0, 100.0).round(1)
    study_hours_week = np.clip(rng.normal(11.4, 4.2, n_rows), 1.0, 28.0).round(1)
    part_time_job_hours = np.clip(rng.poisson(8.5, n_rows), 0, 32).astype(int)
    lms_logins_week = np.clip(rng.normal(6.2, 2.8, n_rows), 0.5, 18.0).round(1)
    ai_tool_hours_week = np.clip(rng.gamma(2.2, 1.0, n_rows), 0.0, 12.0).round(1)
    stress_index = np.clip(
        4.6 + 0.08 * part_time_job_hours - 0.04 * (attendance_pct - 75) + rng.normal(0, 1.5, n_rows),
        1.0,
        10.0,
    ).round(1)
    commute_km = np.clip(rng.gamma(2.6, 3.6, n_rows), 0.5, 42.0).round(1)
    financial_aid_usd_k = np.clip(
        rng.normal(4.8 + scholarship * 5.2, 3.0, n_rows), 0.0, 20.0
    ).round(1)
    tuition_debt = rng.binomial(1, np.clip(0.36 - 0.16 * scholarship, 0.08, 0.55), n_rows)

    # Program baseline adjustments (subtle)
    prog_effect = pd.Series(program).map(
        {
            "Arts & Humanities": -0.05,
            "Business": 0.02,
            "Computer Science": 0.03,
            "Education": 0.01,
            "Engineering": -0.01,
            "Law": 0.04,
            "Natural Sciences": 0.03,
        }
    ).to_numpy()

    # Latent academic performance -> final_gpa
    final_gpa = np.clip(
        0.52 * high_school_gpa
        + 0.022 * attendance_pct
        + 0.035 * study_hours_week
        + 0.018 * lms_logins_week
        - 0.022 * part_time_job_hours
        - 0.065 * stress_index
        - 0.14 * tuition_debt
        + 0.12 * scholarship
        - 0.90
        + rng.normal(0, 0.28, n_rows),
        0.70,
        4.00,
    ).round(2)

    # Calibrated log-odds mirroring the user's LR coefficients
    z_gpa = (final_gpa - final_gpa.mean()) / final_gpa.std()
    z_att = (attendance_pct - attendance_pct.mean()) / attendance_pct.std()
    z_job = (part_time_job_hours - part_time_job_hours.mean()) / part_time_job_hours.std()
    z_stress = (stress_index - stress_index.mean()) / stress_index.std()
    z_study = (study_hours_week - study_hours_week.mean()) / study_hours_week.std()
    z_lms = (lms_logins_week - lms_logins_week.mean()) / lms_logins_week.std()
    z_hs = (high_school_gpa - high_school_gpa.mean()) / high_school_gpa.std()

    logit = (
        -2.75
        - 3.45 * z_gpa
        - 0.80 * z_att
        + 0.45 * z_job
        + 0.40 * z_stress
        + 0.58 * tuition_debt
        - 0.36 * scholarship
        - 0.22 * z_study
        - 0.15 * z_lms
        - 0.12 * z_hs
        + 0.08 * (commute_km > 18).astype(float)
        + prog_effect
        + rng.normal(0, 0.55, n_rows)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    dropout = rng.binomial(1, prob, n_rows)

    df = pd.DataFrame(
        {
            "student_id": student_id,
            "age_at_enrollment": age_at_enrollment,
            "gender": gender,
            "international": international,
            "scholarship": scholarship,
            "program": program,
            "high_school_gpa": high_school_gpa,
            "admission_score": admission_score,
            "attendance_pct": attendance_pct,
            "study_hours_week": study_hours_week,
            "part_time_job_hours": part_time_job_hours,
            "lms_logins_week": lms_logins_week,
            "ai_tool_hours_week": ai_tool_hours_week,
            "stress_index": stress_index,
            "commute_km": commute_km,
            "financial_aid_usd_k": financial_aid_usd_k,
            "tuition_debt": tuition_debt,
            "final_gpa": final_gpa,
            "dropout": dropout,
        }
    )
    return df


def _build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols),
        ]
    )


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 65) -> list[dict[str, float]]:
    if len(x) <= max_points:
        idxs = np.arange(len(x))
    else:
        idxs = np.unique(np.linspace(0, len(x) - 1, max_points).round().astype(int))
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idxs]


def _make_models() -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "MLP (Neural Net)": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=250,
            early_stopping=True,
            random_state=42,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=120, class_weight="balanced", random_state=42, n_jobs=1
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120, class_weight="balanced", random_state=42, n_jobs=1
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=42
        ),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=7),
    }


def _clean_feature_name(raw_name: str) -> str:
    if raw_name.startswith("num__"):
        col = raw_name.replace("num__", "", 1)
        return FEATURE_LABELS.get(col, col)
    if raw_name.startswith("cat__"):
        rest = raw_name.replace("cat__", "", 1)
        for cat in CAT_COLS:
            prefix = f"{cat}_"
            if rest.startswith(prefix):
                val = rest[len(prefix) :]
                return f"{FEATURE_LABELS.get(cat, cat)}: {val}"
        return rest
    return raw_name


def _train_mode(
    df: pd.DataFrame,
    mode_name: str,
    exclude_cols: list[str],
) -> dict[str, Any]:
    num_cols = [c for c in NUM_COLS if c in df.columns and c not in exclude_cols]
    cat_cols = [c for c in CAT_COLS if c in df.columns and c not in exclude_cols]
    feature_cols = num_cols + cat_cols

    X = df[feature_cols].copy()
    y = df[TARGET_COL].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = _build_preprocessor(num_cols, cat_cols)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = _make_models()

    leaderboard: list[dict[str, Any]] = []
    roc_curves: dict[str, list[dict[str, float]]] = {}
    confusion_matrices: dict[str, list[list[int]]] = {}
    lr_coefficients: list[dict[str, Any]] = []
    gb_importances: list[dict[str, Any]] = []
    best_lr_threshold = 0.50

    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])

        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "f1"],
            n_jobs=1,
        )

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred).tolist()
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        metrics_row = {
            "model": name,
            "cv_roc_auc": round(float(cv_scores["test_roc_auc"].mean()), 4),
            "cv_f1": round(float(cv_scores["test_f1"].mean()), 4),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        }
        leaderboard.append(metrics_row)
        roc_curves[name] = _downsample_curve(fpr, tpr, max_points=60)
        confusion_matrices[name] = cm

        if name == "Logistic Regression":
            joblib.dump(pipe, ARTIFACTS_DIR / f"model_{mode_name}_lr.joblib")
            # Out-of-fold threshold tuning for optimal F1
            oof_proba = cross_val_predict(
                pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
            )[:, 1]
            precs, recs, threshs = precision_recall_curve(y_train, oof_proba)
            f1s = 2 * (precs[:-1] * recs[:-1]) / (precs[:-1] + recs[:-1] + 1e-12)
            best_idx = int(np.argmax(f1s))
            best_lr_threshold = round(float(threshs[best_idx]), 3)
            tuned_pred = (y_proba >= best_lr_threshold).astype(int)
            metrics_row["tuned_threshold"] = best_lr_threshold
            metrics_row["tuned_f1"] = round(float(f1_score(y_test, tuned_pred, zero_division=0)), 4)
            metrics_row["tuned_precision"] = round(
                float(precision_score(y_test, tuned_pred, zero_division=0)), 4
            )
            metrics_row["tuned_recall"] = round(
                float(recall_score(y_test, tuned_pred, zero_division=0)), 4
            )
            metrics_row["tuned_cm"] = confusion_matrix(y_test, tuned_pred).tolist()

            feat_names = pipe.named_steps["preprocess"].get_feature_names_out()
            coefs = pipe.named_steps["model"].coef_[0]
            coef_items = [
                {
                    "raw_feature": str(fn),
                    "feature": _clean_feature_name(str(fn)),
                    "coefficient": round(float(c), 4),
                    "abs_coef": round(float(abs(c)), 4),
                    "direction": "risk" if c > 0 else "protective",
                }
                for fn, c in zip(feat_names, coefs)
            ]
            coef_items.sort(key=lambda d: d["abs_coef"], reverse=True)
            lr_coefficients = coef_items

        elif name == "Gradient Boosting":
            joblib.dump(pipe, ARTIFACTS_DIR / f"model_{mode_name}_gb.joblib")
            feat_names = pipe.named_steps["preprocess"].get_feature_names_out()
            imps = pipe.named_steps["model"].feature_importances_
            imp_items = [
                {
                    "raw_feature": str(fn),
                    "feature": _clean_feature_name(str(fn)),
                    "importance": round(float(v), 4),
                }
                for fn, v in zip(feat_names, imps)
            ]
            imp_items.sort(key=lambda d: d["importance"], reverse=True)
            gb_importances = imp_items

    leaderboard.sort(key=lambda r: r["roc_auc"], reverse=True)

    return {
        "mode": mode_name,
        "label": "Full Model (with Final GPA)" if mode_name == "full" else "Early-Warning Model (No Final GPA)",
        "feature_count": len(feature_cols),
        "feature_cols": feature_cols,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "leaderboard": leaderboard,
        "roc_curves": roc_curves,
        "confusion_matrices": confusion_matrices,
        "lr_coefficients": lr_coefficients,
        "gb_importances": gb_importances,
        "best_lr_threshold": best_lr_threshold,
    }


def _compute_feature_stats(df: pd.DataFrame) -> dict[str, Any]:
    numeric_stats: dict[str, dict[str, float]] = {}
    for col in NUM_COLS:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        numeric_stats[col] = {
            "label": FEATURE_LABELS.get(col, col),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "median": round(float(s.median()), 2),
            "mean": round(float(s.mean()), 2),
            "std": round(float(s.std()), 2),
        }

    categories = {
        "gender": sorted([str(x) for x in df["gender"].dropna().unique().tolist()]),
        "program": sorted([str(x) for x in df["program"].dropna().unique().tolist()]),
    }

    presets = [
        {
            "id": "thriving",
            "name": "Thriving Scholar",
            "badge": "Low Risk Example",
            "description": "Strong attendance, high GPA, scholarship support, balanced workload.",
            "values": {
                "age_at_enrollment": 19,
                "gender": categories["gender"][0] if categories["gender"] else "Female",
                "international": 0,
                "scholarship": 1,
                "program": "Computer Science" if "Computer Science" in categories["program"] else categories["program"][0],
                "high_school_gpa": 3.72,
                "admission_score": 84,
                "attendance_pct": 93.5,
                "study_hours_week": 16.5,
                "part_time_job_hours": 3,
                "lms_logins_week": 10.2,
                "ai_tool_hours_week": 2.4,
                "stress_index": 3.2,
                "commute_km": 4.8,
                "financial_aid_usd_k": 11.5,
                "tuition_debt": 0,
                "final_gpa": 3.68,
            },
        },
        {
            "id": "moderate",
            "name": "Overworked Commuter",
            "badge": "Moderate Watch",
            "description": "Average GPA, long commute, heavy part-time hours, rising stress.",
            "values": {
                "age_at_enrollment": 21,
                "gender": categories["gender"][-1] if "Male" not in categories["gender"] else "Male",
                "international": 0,
                "scholarship": 0,
                "program": "Business" if "Business" in categories["program"] else categories["program"][0],
                "high_school_gpa": 2.95,
                "admission_score": 66,
                "attendance_pct": 74.0,
                "study_hours_week": 7.5,
                "part_time_job_hours": 20,
                "lms_logins_week": 4.6,
                "ai_tool_hours_week": 3.1,
                "stress_index": 7.1,
                "commute_km": 21.5,
                "financial_aid_usd_k": 3.8,
                "tuition_debt": 1,
                "final_gpa": 2.48,
            },
        },
        {
            "id": "at_risk",
            "name": "High-Risk Alert",
            "badge": "Immediate Support",
            "description": "Low attendance, falling GPA, high stress, tuition debt, heavy job hours.",
            "values": {
                "age_at_enrollment": 22,
                "gender": categories["gender"][0] if categories["gender"] else "Female",
                "international": 0,
                "scholarship": 0,
                "program": "Engineering" if "Engineering" in categories["program"] else categories["program"][0],
                "high_school_gpa": 2.35,
                "admission_score": 56,
                "attendance_pct": 58.0,
                "study_hours_week": 4.0,
                "part_time_job_hours": 26,
                "lms_logins_week": 2.1,
                "ai_tool_hours_week": 1.2,
                "stress_index": 8.8,
                "commute_km": 19.0,
                "financial_aid_usd_k": 1.5,
                "tuition_debt": 1,
                "final_gpa": 1.72,
            },
        },
    ]

    # Program-level dropout rates for education overview insight
    program_rates = (
        df.groupby("program")[TARGET_COL]
        .agg(["count", "mean"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    program_breakdown = [
        {
            "program": str(row["program"]),
            "students": int(row["count"]),
            "dropout_rate": round(float(row["mean"]) * 100, 1),
        }
        for _, row in program_rates.iterrows()
    ]

    return {
        "numeric_stats": numeric_stats,
        "categories": categories,
        "feature_labels": FEATURE_LABELS,
        "presets": presets,
        "program_breakdown": program_breakdown,
    }


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> tuple[bool, list[str]]:
    required = list(ALL_FEATURE_COLS)
    if require_target:
        required.append(TARGET_COL)
    missing = [c for c in required if c not in df.columns]
    return (len(missing) == 0, missing)


def run_training_pipeline(csv_path: Path | None = None, source_label: str = "demo") -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if csv_path is not None and csv_path.exists():
        df = pd.read_csv(csv_path)
    elif USER_CSV_PATH.exists():
        df = pd.read_csv(USER_CSV_PATH)
        source_label = "local_csv"
    elif UPLOADED_CSV_PATH.exists():
        df = pd.read_csv(UPLOADED_CSV_PATH)
        source_label = "uploaded"
    else:
        df = generate_calibrated_sample_data(n_rows=8745, seed=42)
        df.to_csv(SAMPLE_CSV_PATH, index=False)
        source_label = "demo"

    ok, missing = validate_dataframe(df, require_target=True)
    if not ok:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    # Ensure numeric types and clean target
    df = df.copy()
    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[TARGET_COL])
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    unique_targets = set(df[TARGET_COL].unique().tolist())
    if unique_targets != {0, 1}:
        raise ValueError(f"Target column '{TARGET_COL}' must contain both 0 and 1 values.")

    if len(df) < 100:
        raise ValueError("Please provide at least 100 rows to train reliable models.")

    print(f"[EduGuard] Training on {len(df):,} rows (source={source_label})...", flush=True)
    full_results = _train_mode(df, mode_name="full", exclude_cols=[])
    print("[EduGuard] Full mode complete. Training early-warning mode...", flush=True)
    early_results = _train_mode(df, mode_name="early", exclude_cols=["final_gpa"])

    dropout_rate = float(df[TARGET_COL].mean())
    metrics_payload = {
        "data_source": source_label,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_rows": int(len(df)),
        "dropout_count": int(df[TARGET_COL].sum()),
        "retained_count": int((df[TARGET_COL] == 0).sum()),
        "dropout_rate": round(dropout_rate, 4),
        "modes": {
            "full": full_results,
            "early": early_results,
        },
    }

    stats_payload = _compute_feature_stats(df)

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    with open(ARTIFACTS_DIR / "feature_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats_payload, f, indent=2)

    print(
        f"[EduGuard] Done! Full LR ROC-AUC={full_results['leaderboard'][0]['roc_auc']:.4f} | "
        f"Early LR ROC-AUC={early_results['leaderboard'][0]['roc_auc']:.4f}"
    )
    return metrics_payload


if __name__ == "__main__":
    run_training_pipeline()
