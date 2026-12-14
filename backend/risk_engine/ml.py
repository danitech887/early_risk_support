import json
import os
from datetime import datetime, timezone as datetime_timezone
from pathlib import Path

from django.conf import settings
from django.db import transaction
from django.db.models import F

from .models import RiskAssessment, StudentTermRecord
from .services import FEATURE_LABELS, FEATURE_NAMES, SUPPORT_BY_FEATURE, record_features


def artifact_paths():
    artifact_dir = Path(os.environ.get(
        "ML_ARTIFACT_DIR",
        Path(settings.BASE_DIR) / "ml_artifacts",
    ))
    return artifact_dir / "student_risk_lgb.txt", artifact_dir / "student_risk_metadata.json"


def _matrix(records, np):
    return np.asarray(
        [
            [
                float(features[name]) if features[name] is not None else np.nan
                for name in FEATURE_NAMES
            ]
            for features in records
        ],
        dtype=float,
    )


def train_model():
    try:
        import lightgbm as lgb
        import numpy as np
        from sklearn.metrics import precision_score, recall_score
    except ImportError as exc:
        raise RuntimeError(
            "Install the requirements in project/backend/requirements.txt before training."
        ) from exc

    all_records = StudentTermRecord.objects.filter(end_term_mean__isnull=False)
    if StudentTermRecord.objects.filter(cohort__is_demo=False).exists():
        training_records = all_records.filter(
            cohort__is_demo=False,
            cohort__assessment_date__gt=F("cohort__cutoff_date"),
            recorded_at__date__gt=F("cohort__cutoff_date"),
            features_recorded_at__date__lte=F("cohort__cutoff_date"),
        )
        training_source = "uploaded"
    else:
        training_records = all_records.filter(cohort__is_demo=True)
        training_source = "synthetic_demo"
    records = list(
        training_records
        .select_related("student", "cohort")
        .order_by("cohort__year", "cohort__term_number", "student_id")
    )
    if not records:
        raise ValueError(
            "There are no eligible labeled records to train on. Uploaded outcomes must be "
            "assessed and recorded after the 35-day cutoff."
        )
    periods = sorted({record.cohort.period for record in records})
    if len(periods) < 3:
        raise ValueError(
            f"Training needs at least 3 eligible cohorts; found {len(periods)}."
        )

    grouped = {period: [] for period in periods}
    for record in records:
        grouped[record.cohort.period].append(record)

    train_periods = periods[:-2]
    validation_period = periods[-2]
    holdout_period = periods[-1]
    train_records = [record for period in train_periods for record in grouped[period]]
    validation_records = grouped[validation_period]
    holdout_records = grouped[holdout_period]

    for label, split in (
        ("training", train_records),
        ("validation", validation_records),
        ("holdout", holdout_records),
    ):
        labels = {int(record.end_term_mean < 50) for record in split}
        minimum = 20 if label == "training" else 10
        if len(split) < minimum or len(labels) != 2:
            raise ValueError(
                f"The {label} split needs at least {minimum} students and both outcome classes; "
                f"found {len(split)} students and {len(labels)} class(es)."
            )

    def targets(split):
        return np.asarray([int(record.end_term_mean < 50) for record in split], dtype=int)

    def classifier():
        return lgb.LGBMClassifier(
            class_weight="balanced",
            n_estimators=140,
            learning_rate=0.045,
            max_depth=4,
            num_leaves=15,
            n_jobs=1,
            random_state=42,
            verbosity=-1,
        )

    validation_model = classifier()
    validation_model.fit(
        _matrix([record_features(record) for record in train_records], np),
        targets(train_records),
    )
    validation_probabilities = validation_model.predict_proba(
        _matrix([record_features(record) for record in validation_records], np)
    )[:, 1]
    validation_targets = targets(validation_records)

    candidates = []
    for threshold in np.linspace(0.2, 0.8, 61):
        predictions = validation_probabilities >= threshold
        precision = precision_score(validation_targets, predictions, zero_division=0)
        recall = recall_score(validation_targets, predictions, zero_division=0)
        if precision >= 0.3:
            candidates.append((recall, precision, float(threshold)))
    if candidates:
        recall, precision, threshold = max(candidates, key=lambda row: (row[0], row[1], row[2]))
    else:
        threshold = 0.5
        predictions = validation_probabilities >= threshold
        recall = recall_score(validation_targets, predictions, zero_division=0)
        precision = precision_score(validation_targets, predictions, zero_division=0)

    evaluation_records = train_records + validation_records
    evaluation_model = classifier()
    evaluation_model.fit(
        _matrix([record_features(record) for record in evaluation_records], np),
        targets(evaluation_records),
    )
    holdout_probabilities = evaluation_model.predict_proba(
        _matrix([record_features(record) for record in holdout_records], np)
    )[:, 1]
    holdout_targets = targets(holdout_records)
    holdout_predictions = holdout_probabilities >= threshold
    holdout_precision = precision_score(holdout_targets, holdout_predictions, zero_division=0)
    holdout_recall = recall_score(holdout_targets, holdout_predictions, zero_division=0)

    final_model = classifier()
    final_model.fit(
        _matrix([record_features(record) for record in records], np),
        targets(records),
    )
    model_path, metadata_path = artifact_paths()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    final_model.booster_.save_model(str(model_path))
    metadata = {
        "feature_names": list(FEATURE_NAMES),
        "threshold": threshold,
        "outcome": "academic_failure",
        "label_definition": "student mean End Term mark below 50",
        "training_examples": len(records),
        "training_cohorts": [list(period) for period in periods],
        "training_rows": len(train_records),
        "validation_cohort": list(validation_period),
        "validation_precision": precision,
        "validation_recall": recall,
        "holdout_cohort": list(holdout_period),
        "holdout_precision": holdout_precision,
        "holdout_recall": holdout_recall,
        "trained_at": datetime.now(datetime_timezone.utc).isoformat(),
        "demo_data": all(record.student.is_demo for record in records),
        "training_source": training_source,
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    return metadata


def load_model():
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError("LightGBM is not installed in the project environment.") from exc

    model_path, metadata_path = artifact_paths()
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("The classifier has not been trained yet.")
    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    if metadata.get("feature_names") != list(FEATURE_NAMES):
        raise RuntimeError("The saved classifier uses an incompatible feature schema.")
    return lgb.Booster(model_file=str(model_path)), metadata


def _shap_matrix(model, matrix):
    try:
        import shap
    except ImportError as exc:
        raise RuntimeError("SHAP is not installed in the project environment.") from exc

    values = shap.TreeExplainer(model).shap_values(matrix)
    if isinstance(values, list):
        values = values[-1]
    values = values if hasattr(values, "shape") else __import__("numpy").asarray(values)
    if len(values.shape) == 3:
        values = values[:, :, -1]
    if values.shape != (matrix.shape[0], len(FEATURE_NAMES)):
        raise RuntimeError("SHAP returned an unsupported explanation shape.")
    return values


def _explain(feature, value, contribution):
    label = FEATURE_LABELS[feature]
    if feature == "attendance_rate_midterm":
        detail = f"{value:.0%} attendance recorded by the cutoff."
    elif feature in ("prior_term_mean", "current_cat_mean"):
        detail = f"Average recorded score: {value:.1f}."
    elif feature == "score_delta":
        detail = f"Change from the previous term: {value:+.1f} points."
    elif feature == "fee_balance_ratio":
        detail = f"Estimated unpaid share: {value:.0%}."
    else:
        detail = f"Recorded value: {value:g}."
    direction = "increases" if contribution > 0 else "reduces"
    return {
        "feature": feature,
        "label": label,
        "value": value,
        "contribution": float(contribution),
        "direction": direction,
        "explanation": f"{label} {direction} the estimated academic-failure risk. {detail}",
    }


@transaction.atomic
def score_cohort(cohort_id):
    import numpy as np

    model, metadata = load_model()
    cohort_is_demo = StudentTermRecord.objects.filter(
        cohort_id=cohort_id,
        cohort__is_demo=True,
    ).exists()
    if not cohort_is_demo and metadata.get("demo_data", False):
        raise ValueError(
            "The available model was trained on synthetic demo data. Upload enough eligible "
            "historical labeled cohorts and train a model before scoring real student records."
        )
    records = list(
        StudentTermRecord.objects.filter(cohort_id=cohort_id)
        .select_related("student", "cohort")
        .order_by("student__registration_no")
    )
    if records and not records[0].cohort.is_demo:
        records = [record for record in records if record.end_term_mean is None]
    if not records:
        raise ValueError("This cohort has no unlabeled prediction rows to score.")

    scoreable_records = [
        record
        for record in records
        if record.attendance_rate_midterm is not None
        or record.current_cat_mean is not None
        or record.missing_assignments > 0
    ]
    unscored_count = len(records) - len(scoreable_records)
    if unscored_count:
        RiskAssessment.objects.filter(record__in=[
            record for record in records if record not in scoreable_records
        ]).delete()
    if not scoreable_records:
        return [], unscored_count

    records = scoreable_records
    feature_rows = [record_features(record) for record in records]
    matrix = _matrix(feature_rows, np)
    probabilities = model.predict(matrix)
    contributions = _shap_matrix(model, matrix)
    threshold = float(metadata["threshold"])
    assessments = []
    for index, record in enumerate(records):
        probability = float(probabilities[index])
        risk_level = (
            "HIGH" if probability >= max(0.65, threshold + 0.15)
            else "MODERATE" if probability >= threshold
            else "LOW"
        )
        drivers = []
        for feature_index, feature in enumerate(FEATURE_NAMES):
            value = feature_rows[index][feature]
            contribution = float(contributions[index, feature_index])
            if value is not None and contribution > 0:
                drivers.append(_explain(feature, float(value), contribution))
        drivers.sort(key=lambda item: item["contribution"], reverse=True)
        drivers = drivers[:3]
        support = list(dict.fromkeys(
            SUPPORT_BY_FEATURE[driver["feature"]] for driver in drivers
        ))
        assessment, _ = RiskAssessment.objects.update_or_create(
            record=record,
            defaults={
                "risk_probability": probability,
                "risk_level": risk_level,
                "key_drivers": drivers,
                "recommended_support": support,
            },
        )
        assessments.append(assessment)
    return assessments, unscored_count
