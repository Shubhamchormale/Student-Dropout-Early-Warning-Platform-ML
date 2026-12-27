"""
EduGuard AI — Flask Backend API & Animated Education Web App
Serves REST endpoints for single prediction, batch CSV screening,
model comparison insights, and live dataset retraining.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

from train_models import (
    ALL_FEATURE_COLS,
    ARTIFACTS_DIR,
    CAT_COLS,
    FEATURE_LABELS,
    ID_COL,
    NUM_COLS,
    SAMPLE_CSV_PATH,
    TARGET_COL,
    UPLOADED_CSV_PATH,
    run_training_pipeline,
    validate_dataframe,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit

# In-memory cache of loaded artifacts
STATE: dict[str, Any] = {
    "metrics": None,
    "stats": None,
    "models": {},
}


def load_artifacts(auto_train: bool = True) -> None:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    stats_path = ARTIFACTS_DIR / "feature_stats.json"
    required_files = [
        metrics_path,
        stats_path,
        ARTIFACTS_DIR / "model_full_lr.joblib",
        ARTIFACTS_DIR / "model_full_gb.joblib",
        ARTIFACTS_DIR / "model_early_lr.joblib",
        ARTIFACTS_DIR / "model_early_gb.joblib",
    ]
    if not all(p.exists() for p in required_files):
        if auto_train:
            run_training_pipeline()
        else:
            raise FileNotFoundError("Model artifacts missing. Run train_models.py first.")

    with open(metrics_path, "r", encoding="utf-8") as f:
        STATE["metrics"] = json.load(f)
    with open(stats_path, "r", encoding="utf-8") as f:
        STATE["stats"] = json.load(f)

    STATE["models"] = {
        ("full", "lr"): joblib.load(ARTIFACTS_DIR / "model_full_lr.joblib"),
        ("full", "gb"): joblib.load(ARTIFACTS_DIR / "model_full_gb.joblib"),
        ("early", "lr"): joblib.load(ARTIFACTS_DIR / "model_early_lr.joblib"),
        ("early", "gb"): joblib.load(ARTIFACTS_DIR / "model_early_gb.joblib"),
    }


def _sanitize_student_input(payload: dict[str, Any], feature_cols: list[str]) -> pd.DataFrame:
    stats = STATE["stats"]["numeric_stats"]
    cats = STATE["stats"]["categories"]
    row: dict[str, Any] = {}
    for col in feature_cols:
        val = payload.get(col)
        if col in NUM_COLS:
            if val is None or val == "":
                row[col] = stats[col]["median"]
            else:
                try:
                    row[col] = float(val)
                except (TypeError, ValueError):
                    row[col] = stats[col]["median"]
        else:
            fallback = cats.get(col, [""])[0] if cats.get(col) else "Unknown"
            row[col] = str(val).strip() if val not in (None, "") else fallback
    return pd.DataFrame([row])


def _clean_feature_label(raw_name: str) -> str:
    if raw_name.startswith("num__"):
        col = raw_name.replace("num__", "", 1)
        return FEATURE_LABELS.get(col, col)
    if raw_name.startswith("cat__"):
        rest = raw_name.replace("cat__", "", 1)
        for cat in CAT_COLS:
            prefix = f"{cat}_"
            if rest.startswith(prefix):
                return f"{FEATURE_LABELS.get(cat, cat)}: {rest[len(prefix):]}"
    return raw_name


def _compute_local_contributions(mode: str, df_row: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Exact log-odds contribution for each active feature from the Logistic Regression
    pipeline (standardized_value * coefficient). Clearly explains why a specific student
    was flagged as higher or lower risk.
    """
    lr_pipe = STATE["models"][(mode, "lr")]
    prep = lr_pipe.named_steps["preprocess"]
    model = lr_pipe.named_steps["model"]

    transformed = prep.transform(df_row)[0]
    feat_names = prep.get_feature_names_out()
    coefs = model.coef_[0]

    items = []
    for raw_name, x_val, coef in zip(feat_names, transformed, coefs):
        contribution = float(x_val * coef)
        # Skip inactive one-hot categories (zero contribution)
        if raw_name.startswith("cat__") and abs(x_val) < 1e-9:
            continue
        items.append(
            {
                "raw_feature": str(raw_name),
                "feature": _clean_feature_label(str(raw_name)),
                "impact": round(contribution, 3),
                "abs_impact": round(abs(contribution), 3),
                "direction": "risk" if contribution > 0 else "protective",
            }
        )
    items.sort(key=lambda d: d["abs_impact"], reverse=True)
    return items[:8]


def _generate_recommendations(student: dict[str, Any], risk_band: str, mode: str) -> list[dict[str, str]]:
    recs: list[dict[str, str]] = []
    gpa_key = "final_gpa" if mode == "full" else "high_school_gpa"
    gpa_val = float(student.get(gpa_key, 3.0))
    att = float(student.get("attendance_pct", 80.0))
    job = float(student.get("part_time_job_hours", 0.0))
    stress = float(student.get("stress_index", 5.0))
    debt = int(float(student.get("tuition_debt", 0)))
    scholarship = int(float(student.get("scholarship", 0)))
    study = float(student.get("study_hours_week", 10.0))
    lms = float(student.get("lms_logins_week", 6.0))
    commute = float(student.get("commute_km", 8.0))

    if mode == "full" and gpa_val < 2.5:
        recs.append(
            {
                "title": "Urgent Academic Recovery Plan",
                "detail": f"Current GPA ({gpa_val:.2f}) is the strongest risk driver. Pair with a peer tutor and schedule mid-term grade check-ins.",
                "category": "Academic",
                "priority": "high",
            }
        )
    if att < 75:
        recs.append(
            {
                "title": "Attendance Check-In Outreach",
                "detail": f"Attendance at {att:.1f}% signals disengagement risk. Send a supportive advisor message and review schedule barriers.",
                "category": "Engagement",
                "priority": "high" if att < 65 else "medium",
            }
        )
    if job >= 16:
        recs.append(
            {
                "title": "Flexible Study & Workload Planning",
                "detail": f"Working {int(job)} hrs/week competes with study time. Offer evening lab slots or lighter course load guidance.",
                "category": "Workload",
                "priority": "high" if job >= 22 else "medium",
            }
        )
    if stress >= 7.0:
        recs.append(
            {
                "title": "Campus Wellbeing Referral",
                "detail": f"High stress index ({stress:.1f}/10). Connect the student with counseling workshops, mindfulness support, or time coaching.",
                "category": "Wellbeing",
                "priority": "high" if stress >= 8.0 else "medium",
            }
        )
    if debt == 1 and scholarship == 0:
        recs.append(
            {
                "title": "Financial Aid & Emergency Grant Review",
                "detail": "Active tuition debt without scholarship coverage increases dropout pressure. Review bursary or payment-plan eligibility.",
                "category": "Financial",
                "priority": "medium",
            }
        )
    if study < 7.0 or lms < 4.0:
        recs.append(
            {
                "title": "Digital Engagement & Study Habits Boost",
                "detail": f"Low study time ({study:.1f} hrs/wk) or LMS activity ({lms:.1f} logins/wk). Invite to structured study groups.",
                "category": "Habits",
                "priority": "medium",
            }
        )
    if commute >= 18:
        recs.append(
            {
                "title": "Hybrid Learning / Transit Support",
                "detail": f"Long commute ({commute:.1f} km). Consider recorded lecture access or transit stipend options to protect attendance.",
                "category": "Access",
                "priority": "low",
            }
        )

    if not recs:
        if risk_band == "low":
            recs.append(
                {
                    "title": "Maintain Momentum & Peer Mentoring",
                    "detail": "Academic, financial, and wellbeing indicators are healthy. Encourage participation in peer mentoring or honors programs.",
                    "category": "Retention",
                    "priority": "low",
                }
            )
        else:
            recs.append(
                {
                    "title": "Proactive Advisor Check-In",
                    "detail": "Schedule a brief 15-minute check-in to monitor upcoming exams, workload balance, and campus support needs.",
                    "category": "Advising",
                    "priority": "medium",
                }
            )
    return recs[:4]


def _risk_band(prob: float, threshold: float) -> tuple[str, str]:
    if prob >= max(threshold, 0.50) or prob >= 0.65:
        return "high", "High Dropout Risk"
    if prob >= min(threshold, 0.32):
        return "medium", "Moderate Watch"
    return "low", "Low Risk"


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/health")
def health() -> Response:
    return jsonify(
        {
            "status": "ok",
            "data_source": STATE["metrics"]["data_source"],
            "total_rows": STATE["metrics"]["total_rows"],
        }
    )


@app.route("/api/overview")
def overview() -> Response:
    return jsonify(
        {
            "metrics": STATE["metrics"],
            "stats": STATE["stats"],
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict() -> Response:
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "full")
    if mode not in ("full", "early"):
        mode = "full"

    model_key = payload.get("model", "lr")
    if model_key not in ("lr", "gb"):
        model_key = "lr"

    mode_meta = STATE["metrics"]["modes"][mode]
    default_thresh = mode_meta["best_lr_threshold"] if model_key == "lr" else 0.50
    try:
        threshold = float(payload.get("threshold", default_thresh))
        threshold = max(0.10, min(0.90, threshold))
    except (TypeError, ValueError):
        threshold = default_thresh

    feature_cols = mode_meta["feature_cols"]
    student_data = payload.get("student", payload)
    df_row = _sanitize_student_input(student_data, feature_cols)

    lr_proba = float(STATE["models"][(mode, "lr")].predict_proba(df_row)[0, 1])
    gb_proba = float(STATE["models"][(mode, "gb")].predict_proba(df_row)[0, 1])

    active_proba = lr_proba if model_key == "lr" else gb_proba
    predicted_dropout = int(active_proba >= threshold)
    band, band_label = _risk_band(active_proba, threshold)

    contributions = _compute_local_contributions(mode, df_row)
    recs = _generate_recommendations(df_row.iloc[0].to_dict(), band, mode)

    return jsonify(
        {
            "mode": mode,
            "model": model_key,
            "model_name": "Logistic Regression" if model_key == "lr" else "Gradient Boosting",
            "threshold": round(threshold, 3),
            "probability": round(active_proba, 4),
            "probability_pct": round(active_proba * 100, 1),
            "predicted_dropout": predicted_dropout,
            "risk_band": band,
            "risk_label": band_label,
            "comparison": {
                "lr_probability_pct": round(lr_proba * 100, 1),
                "gb_probability_pct": round(gb_proba * 100, 1),
            },
            "contributions": contributions,
            "recommendations": recs,
        }
    )


@app.route("/api/predict-batch", methods=["POST"])
def predict_batch() -> Response:
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded."}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename."}), 400

    mode = request.form.get("mode", "full")
    if mode not in ("full", "early"):
        mode = "full"
    model_key = request.form.get("model", "lr")
    if model_key not in ("lr", "gb"):
        model_key = "lr"

    mode_meta = STATE["metrics"]["modes"][mode]
    try:
        threshold = float(request.form.get("threshold", mode_meta["best_lr_threshold"]))
        threshold = max(0.10, min(0.90, threshold))
    except (TypeError, ValueError):
        threshold = 0.50

    try:
        df = pd.read_csv(f)
    except Exception as exc:
        return jsonify({"error": f"Could not parse CSV: {exc}"}), 400

    required_cols = mode_meta["feature_cols"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        return (
            jsonify({"error": f"Missing required columns for {mode} mode: {', '.join(missing)}"}),
            400,
        )

    if len(df) == 0:
        return jsonify({"error": "Uploaded CSV has no rows."}), 400

    if len(df) > 20000:
        return jsonify({"error": "Please upload 20,000 rows or fewer for batch screening."}), 400

    X = df[required_cols].copy()
    for col in mode_meta["num_cols"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    pipe = STATE["models"][(mode, model_key)]
    probas = pipe.predict_proba(X)[:, 1]

    # Build histogram bins (10 bins: 0-10% ... 90-100%)
    counts, _ = np.histogram(probas * 100, bins=np.linspace(0, 100, 11))
    histogram = [
        {"range": f"{i*10}–{(i+1)*10}%", "count": int(c)} for i, c in enumerate(counts)
    ]

    ids = df[ID_COL].astype(str).tolist() if ID_COL in df.columns else [f"ROW-{i+1:04d}" for i in range(len(df))]
    programs = df["program"].astype(str).tolist() if "program" in df.columns else ["—"] * len(df)
    attendances = pd.to_numeric(df["attendance_pct"], errors="coerce").fillna(0).round(1).tolist()
    gpas = (
        pd.to_numeric(df["final_gpa"], errors="coerce").fillna(0).round(2).tolist()
        if "final_gpa" in df.columns
        else [None] * len(df)
    )
    stresses = pd.to_numeric(df["stress_index"], errors="coerce").fillna(0).round(1).tolist()
    jobs = pd.to_numeric(df["part_time_job_hours"], errors="coerce").fillna(0).round(0).astype(int).tolist()

    rows = []
    high_cnt = med_cnt = low_cnt = 0
    for i, p in enumerate(probas):
        band, label = _risk_band(float(p), threshold)
        if band == "high":
            high_cnt += 1
        elif band == "medium":
            med_cnt += 1
        else:
            low_cnt += 1
        rows.append(
            {
                "student_id": ids[i],
                "program": programs[i],
                "attendance_pct": float(attendances[i]),
                "final_gpa": None if gpas[i] is None else float(gpas[i]),
                "stress_index": float(stresses[i]),
                "part_time_job_hours": int(jobs[i]),
                "probability_pct": round(float(p) * 100, 1),
                "flagged": int(p >= threshold),
                "risk_band": band,
                "risk_label": label,
            }
        )

    rows.sort(key=lambda r: r["probability_pct"], reverse=True)

    return jsonify(
        {
            "summary": {
                "total": int(len(rows)),
                "high_risk": high_cnt,
                "moderate_risk": med_cnt,
                "low_risk": low_cnt,
                "flagged_count": int(sum(r["flagged"] for r in rows)),
                "avg_risk_pct": round(float(probas.mean() * 100), 1),
                "threshold": round(threshold, 3),
                "mode": mode,
                "model_name": "Logistic Regression" if model_key == "lr" else "Gradient Boosting",
            },
            "histogram": histogram,
            "rows": rows[:500],
            "truncated": len(rows) > 500,
        }
    )


@app.route("/api/sample-csv")
def sample_csv() -> Response:
    if not SAMPLE_CSV_PATH.exists():
        run_training_pipeline()
    df = pd.read_csv(SAMPLE_CSV_PATH).sample(n=60, random_state=7)
    cols = [ID_COL] + [c for c in ALL_FEATURE_COLS if c in df.columns]
    buf = io.StringIO()
    df[cols].to_csv(buf, index=False)
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_students_for_screening.csv"},
    )


@app.route("/api/retrain", methods=["POST"])
def retrain() -> Response:
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded."}), 400
    f = request.files["file"]
    if not f.filename or not f.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a valid .csv file."}), 400

    try:
        preview_df = pd.read_csv(f)
    except Exception as exc:
        return jsonify({"error": f"Unable to read CSV: {exc}"}), 400

    ok, missing = validate_dataframe(preview_df, require_target=True)
    if not ok:
        return (
            jsonify(
                {
                    "error": f"Missing required columns: {', '.join(missing)}. Make sure you exported df_clean including '{TARGET_COL}'."
                }
            ),
            400,
        )

    try:
        UPLOADED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        preview_df.to_csv(UPLOADED_CSV_PATH, index=False)
        run_training_pipeline(csv_path=UPLOADED_CSV_PATH, source_label="uploaded")
        load_artifacts(auto_train=False)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Training failed: {exc}"}), 500

    return jsonify(
        {
            "status": "retrained",
            "metrics": STATE["metrics"],
            "stats": STATE["stats"],
        }
    )


load_artifacts(auto_train=True)

if __name__ == "__main__":
    print("\n  EduGuard AI is running at http://127.0.0.1:5000\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
