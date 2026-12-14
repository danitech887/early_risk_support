FEATURE_NAMES = (
    "attendance_rate_midterm",
    "consecutive_absences_max",
    "prior_term_mean",
    "current_cat_mean",
    "score_delta",
    "missing_assignments",
    "failing_learning_areas",
    "fee_balance_ratio",
)

FEATURE_LABELS = {
    "attendance_rate_midterm": "Mid-term attendance",
    "consecutive_absences_max": "Consecutive absences",
    "prior_term_mean": "Prior-term average",
    "current_cat_mean": "Current CAT average",
    "score_delta": "Change in scores",
    "missing_assignments": "Missing assignments",
    "failing_learning_areas": "Learning areas below 50%",
    "fee_balance_ratio": "Unpaid fee proportion",
}

SUPPORT_BY_FEATURE = {
    "attendance_rate_midterm": "Check the attendance record and arrange a supportive check-in.",
    "consecutive_absences_max": "Ask about attendance barriers and agree on a practical follow-up plan.",
    "prior_term_mean": "Review previous-term work and agree on targeted catch-up support.",
    "current_cat_mean": "Review recent CAT work and set a short, achievable learning goal.",
    "score_delta": "Compare recent work with prior results and check in about changing learning needs.",
    "missing_assignments": "Confirm assignments were received and offer supervised completion time.",
    "failing_learning_areas": "Arrange focused small-group or one-to-one learning support.",
    "fee_balance_ratio": "Confidentially check for access barriers and discuss available support.",
}


def record_features(record):
    prior = record.prior_term_mean
    current = record.current_cat_mean
    return {
        "attendance_rate_midterm": record.attendance_rate_midterm,
        "consecutive_absences_max": record.consecutive_absences_max,
        "prior_term_mean": prior,
        "current_cat_mean": current,
        "score_delta": current - prior if current is not None and prior is not None else None,
        "missing_assignments": record.missing_assignments,
        "failing_learning_areas": record.failing_learning_areas,
        "fee_balance_ratio": record.fee_balance_ratio,
    }
