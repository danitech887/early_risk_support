import csv
import io
import math
from datetime import date, datetime, time

from django.db import transaction
from django.utils import timezone

from .models import RiskAssessment, Student, StudentTermRecord, TermCohort


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_ROWS = 25_000
MAX_REJECTION_DETAILS = 100
SUPPORTED_CUTOFF_DAYS = (35, 50)
REQUIRED_COLUMNS = {
    "registration_no",
    "first_name",
    "surname",
    "grade",
    "stream",
    "year",
    "term_number",
    "first_attendance_date",
    "cutoff_date",
    "features_recorded_at",
    "attendance_rate_midterm",
    "consecutive_absences_max",
    "prior_term_mean",
    "current_cat_mean",
    "missing_assignments",
    "failing_learning_areas",
    "fee_balance_ratio",
    "end_term_mean",
    "assessment_date",
    "recorded_at",
}

FLOAT_RANGES = {
    "attendance_rate_midterm": (0, 1),
    "prior_term_mean": (0, 100),
    "current_cat_mean": (0, 100),
    "fee_balance_ratio": (0, 1),
    "end_term_mean": (0, 100),
}
INTEGER_RANGES = {
    "consecutive_absences_max": (0, 366),
    "missing_assignments": (0, 1000),
    "failing_learning_areas": (0, 100),
}


class CSVImportError(ValueError):
    pass


def _reject_row(rejections, line_number, reason):
    rejections["count"] += 1
    if len(rejections["rows"]) < MAX_REJECTION_DETAILS:
        rejections["rows"].append({"row": line_number, "reason": str(reason)})


def _parse_date(value, field, line_number, required=False):
    value = value.strip()
    if not value:
        if required:
            raise CSVImportError(f"Row {line_number}: {field} is required.")
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise CSVImportError(
            f"Row {line_number}: {field} must use YYYY-MM-DD format."
        ) from exc


def _parse_datetime(value, field, line_number, required=False):
    value = value.strip()
    if not value:
        if required:
            raise CSVImportError(f"Row {line_number}: {field} is required.")
        return None
    try:
        if "T" in value or " " in value:
            parsed = datetime.fromisoformat(value)
        else:
            parsed = datetime.combine(date.fromisoformat(value), time(12, 0))
    except ValueError as exc:
        raise CSVImportError(
            f"Row {line_number}: {field} must use YYYY-MM-DD or ISO timestamp format."
        ) from exc
    if timezone.is_aware(timezone.now()) and timezone.is_naive(parsed):
        parsed = timezone.make_aware(parsed, timezone.get_current_timezone())
    return parsed


def _parse_float(value, field, line_number):
    value = value.strip()
    if not value:
        return None
    try:
        parsed = float(value)
    except ValueError as exc:
        raise CSVImportError(f"Row {line_number}: {field} must be a number or blank.") from exc
    lower, upper = FLOAT_RANGES[field]
    if not math.isfinite(parsed) or not lower <= parsed <= upper:
        raise CSVImportError(
            f"Row {line_number}: {field} must be between {lower} and {upper}."
        )
    return parsed


def _parse_integer(value, field, line_number):
    value = value.strip()
    if not value:
        raise CSVImportError(
            f"Row {line_number}: {field} is required; enter 0 when the count is zero."
        )
    try:
        parsed = int(value)
    except ValueError as exc:
        raise CSVImportError(f"Row {line_number}: {field} must be a whole number.") from exc
    lower, upper = INTEGER_RANGES[field]
    if not lower <= parsed <= upper:
        raise CSVImportError(
            f"Row {line_number}: {field} must be between {lower} and {upper}."
        )
    return parsed


def _required_text(row, field, line_number, maximum):
    value = (row.get(field) or "").strip()
    if not value:
        raise CSVImportError(f"Row {line_number}: {field} is required.")
    if len(value) > maximum:
        raise CSVImportError(
            f"Row {line_number}: {field} cannot exceed {maximum} characters."
        )
    return value


def _parse_student_row(raw_row, line_number):
    row = {key.strip(): (value or "").strip() for key, value in raw_row.items() if key}

    registration_no = _required_text(row, "registration_no", line_number, 32)
    first_name = _required_text(row, "first_name", line_number, 60)
    surname = _required_text(row, "surname", line_number, 60)
    grade = _required_text(row, "grade", line_number, 24)
    stream = (row.get("stream") or "A").strip()
    if len(stream) > 8:
        raise CSVImportError(f"Row {line_number}: stream cannot exceed 8 characters.")

    try:
        year = int(row["year"])
        term_number = int(row["term_number"])
    except ValueError as exc:
        raise CSVImportError(
            f"Row {line_number}: year and term_number must be whole numbers."
        ) from exc
    if not 2000 <= year <= 2100 or term_number not in (1, 2, 3):
        raise CSVImportError(
            f"Row {line_number}: year must be 2000–2100 and term_number 1–3."
        )

    first_attendance = _parse_date(
        row["first_attendance_date"], "first_attendance_date", line_number, required=True
    )
    cutoff_date = _parse_date(row["cutoff_date"], "cutoff_date", line_number, required=True)
    cutoff_days = (cutoff_date - first_attendance).days
    if cutoff_days not in SUPPORTED_CUTOFF_DAYS:
        raise CSVImportError(
            f"Row {line_number}: cutoff_date must be exactly 35 or 50 days after first_attendance_date."
        )
    features_recorded_at = _parse_datetime(
        row["features_recorded_at"], "features_recorded_at", line_number, required=True
    )
    if features_recorded_at.date() > cutoff_date:
        raise CSVImportError(
            f"Row {line_number}: features_recorded_at cannot be after the feature cutoff."
        )

    assessment_date = _parse_date(row["assessment_date"], "assessment_date", line_number)
    outcome_recorded_at = _parse_datetime(row["recorded_at"], "recorded_at", line_number)
    end_term_mean = _parse_float(row["end_term_mean"], "end_term_mean", line_number)
    if end_term_mean is None:
        if assessment_date is not None or outcome_recorded_at is not None:
            raise CSVImportError(
                f"Row {line_number}: keep assessment_date and recorded_at blank for prediction rows."
            )
    elif (
        assessment_date is None
        or outcome_recorded_at is None
        or assessment_date <= cutoff_date
        or outcome_recorded_at.date() <= cutoff_date
    ):
        raise CSVImportError(
            f"Row {line_number}: labeled End Term marks must be assessed and recorded after cutoff_date."
        )

    return {
        "line_number": line_number,
        "registration_no": registration_no,
        "first_name": first_name,
        "surname": surname,
        "grade": grade,
        "stream": stream,
        "year": year,
        "term_number": term_number,
        "first_attendance_date": first_attendance,
        "cutoff_date": cutoff_date,
        "assessment_date": assessment_date,
        "features_recorded_at": features_recorded_at,
        "attendance_rate_midterm": _parse_float(
            row["attendance_rate_midterm"], "attendance_rate_midterm", line_number
        ),
        "consecutive_absences_max": _parse_integer(
            row["consecutive_absences_max"], "consecutive_absences_max", line_number
        ),
        "prior_term_mean": _parse_float(row["prior_term_mean"], "prior_term_mean", line_number),
        "current_cat_mean": _parse_float(
            row["current_cat_mean"], "current_cat_mean", line_number
        ),
        "missing_assignments": _parse_integer(
            row["missing_assignments"], "missing_assignments", line_number
        ),
        "failing_learning_areas": _parse_integer(
            row["failing_learning_areas"], "failing_learning_areas", line_number
        ),
        "fee_balance_ratio": _parse_float(row["fee_balance_ratio"], "fee_balance_ratio", line_number),
        "end_term_mean": end_term_mean,
        "outcome_recorded_at": outcome_recorded_at,
    }


def parse_student_csv(uploaded_file):
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        raise CSVImportError("The CSV file exceeds the 25 MB upload limit.")
    if not uploaded_file.name.lower().endswith(".csv"):
        raise CSVImportError("Upload a UTF-8 encoded .csv file.")

    try:
        text = uploaded_file.read().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CSVImportError("The CSV file must use UTF-8 encoding.") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames:
        raise CSVImportError("The CSV file is empty or has no header row.")
    headers = [header.strip() for header in reader.fieldnames if header]
    if len(headers) != len(set(headers)):
        raise CSVImportError("The CSV header contains duplicate column names.")
    missing_columns = sorted(REQUIRED_COLUMNS - set(headers))
    if missing_columns:
        raise CSVImportError(
            "Missing required columns: " + ", ".join(missing_columns)
        )

    rows = []
    seen_keys = set()
    cohort_metadata = {}
    cohort_assessment_dates = {}
    rejections = {"count": 0, "rows": []}
    for line_number, raw_row in enumerate(reader, start=2):
        if line_number > MAX_UPLOAD_ROWS + 1:
            raise CSVImportError(f"A file can contain at most {MAX_UPLOAD_ROWS} data rows.")
        if not raw_row or not any((value or "").strip() for value in raw_row.values()):
            continue
        if None in raw_row:
            _reject_row(
                rejections,
                line_number,
                f"Row {line_number}: the row has more values than the CSV header.",
            )
            continue
        try:
            row = _parse_student_row(raw_row, line_number)
        except CSVImportError as exc:
            _reject_row(rejections, line_number, exc)
            continue
        if (
            row["attendance_rate_midterm"] is None
            and row["current_cat_mean"] is None
            and row["missing_assignments"] == 0
        ):
            _reject_row(
                rejections,
                line_number,
                f"Row {line_number}: include attendance, current CAT marks, or missing assignments to provide a current-term signal.",
            )
            continue

        key = row["registration_no"], row["year"], row["term_number"]
        if key in seen_keys:
            _reject_row(
                rejections,
                line_number,
                f"Row {line_number}: duplicate registration_no/year/term_number record.",
            )
            continue

        period = row["year"], row["term_number"]
        current_metadata = row["first_attendance_date"], row["cutoff_date"]
        metadata = cohort_metadata.get(period)
        if metadata is not None and metadata != current_metadata:
            _reject_row(
                rejections,
                line_number,
                f"Row {line_number}: all rows in the same year and term must share attendance and cutoff dates.",
            )
            continue

        assessment_date = row["assessment_date"]
        existing_assessment_date = cohort_assessment_dates.get(period)
        if (
            assessment_date is not None
            and existing_assessment_date is not None
            and assessment_date != existing_assessment_date
        ):
            _reject_row(
                rejections,
                line_number,
                f"Row {line_number}: rows in the same year and term must share an assessment date.",
            )
            continue

        seen_keys.add(key)
        cohort_metadata[period] = current_metadata
        if assessment_date is not None:
            cohort_assessment_dates[period] = assessment_date
        rows.append(row)

    if not rows and not rejections["count"]:
        raise CSVImportError("The CSV contains no student data rows.")
    return rows, rejections


@transaction.atomic
def import_student_csv(uploaded_file):
    rows, rejections = parse_student_csv(uploaded_file)
    periods = {(row["year"], row["term_number"]) for row in rows}

    existing_cohorts = {
        (cohort.year, cohort.term_number): cohort
        for cohort in TermCohort.objects.select_for_update().filter(
            is_demo=False,
            year__in=[year for year, _ in periods],
            term_number__in=[term for _, term in periods],
        )
    }

    existing_demo_registrations = set(
        Student.objects.filter(
            is_demo=True,
            registration_no__in={row["registration_no"] for row in rows},
        ).values_list("registration_no", flat=True)
    )
    eligible_rows = []
    for row in rows:
        line_number = row["line_number"]
        period = row["year"], row["term_number"]
        cohort = existing_cohorts.get(period)
        if row["registration_no"] in existing_demo_registrations:
            _reject_row(
                rejections,
                line_number,
                f"Row {line_number}: registration number {row['registration_no']} belongs to a demo student.",
            )
            continue
        if cohort and (
            cohort.first_attendance_date != row["first_attendance_date"]
            or cohort.cutoff_date != row["cutoff_date"]
        ):
            _reject_row(
                rejections,
                line_number,
                f"Row {line_number}: {row['year']} Term {row['term_number']} already exists with different cutoff dates.",
            )
            continue
        if (
            cohort
            and cohort.assessment_date
            and row["assessment_date"]
            and cohort.assessment_date != row["assessment_date"]
        ):
            _reject_row(
                rejections,
                line_number,
                f"Row {line_number}: {row['year']} Term {row['term_number']} has a different assessment date.",
            )
            continue
        eligible_rows.append(row)

    rows = eligible_rows
    periods = {(row["year"], row["term_number"]) for row in rows}
    existing_cohorts = {
        period: cohort for period, cohort in existing_cohorts.items() if period in periods
    }

    student_cache = {}
    cohort_cache = dict(existing_cohorts)
    record_count = 0
    for row in rows:
        student = student_cache.get(row["registration_no"])
        if student is None:
            student, _ = Student.objects.update_or_create(
                registration_no=row["registration_no"],
                defaults={
                    "first_name": row["first_name"],
                    "surname": row["surname"],
                    "grade": row["grade"],
                    "stream": row["stream"],
                    "is_demo": False,
                },
            )
            student_cache[row["registration_no"]] = student

        period = row["year"], row["term_number"]
        cohort = cohort_cache.get(period)
        if cohort is None:
            cohort = TermCohort.objects.create(
                year=row["year"],
                term_number=row["term_number"],
                first_attendance_date=row["first_attendance_date"],
                cutoff_date=row["cutoff_date"],
                assessment_date=row["assessment_date"],
                is_demo=False,
            )
            cohort_cache[period] = cohort
        elif (
            cohort.first_attendance_date != row["first_attendance_date"]
            or cohort.cutoff_date != row["cutoff_date"]
        ):
            raise CSVImportError(
                f"{row['year']} Term {row['term_number']} already exists with different cutoff dates."
            )
        elif (
            cohort.assessment_date
            and row["assessment_date"]
            and cohort.assessment_date != row["assessment_date"]
        ):
            raise CSVImportError(
                f"{row['year']} Term {row['term_number']} has inconsistent assessment dates."
            )
        elif cohort.assessment_date is None and row["assessment_date"] is not None:
            cohort.assessment_date = row["assessment_date"]
            cohort.save(update_fields=["assessment_date"])

        record, created = StudentTermRecord.objects.update_or_create(
            student=student,
            cohort=cohort,
            defaults={
                "attendance_rate_midterm": row["attendance_rate_midterm"],
                "consecutive_absences_max": row["consecutive_absences_max"],
                "prior_term_mean": row["prior_term_mean"],
                "current_cat_mean": row["current_cat_mean"],
                "missing_assignments": row["missing_assignments"],
                "failing_learning_areas": row["failing_learning_areas"],
                "fee_balance_ratio": row["fee_balance_ratio"],
                "features_recorded_at": row["features_recorded_at"],
                "end_term_mean": row["end_term_mean"],
                "recorded_at": (
                    row["outcome_recorded_at"] or row["features_recorded_at"]
                ),
            },
        )
        if not created:
            RiskAssessment.objects.filter(record=record).delete()
        record_count += 1

    imported_cohorts = [cohort_cache[period] for period in sorted(periods)]
    prediction_cohorts = [
        cohort for cohort in imported_cohorts
        if cohort.records.filter(end_term_mean__isnull=True).exists()
    ]
    return {
        "students": len(student_cache),
        "records": record_count,
        "cohorts": [
            {
                "id": cohort.id,
                "year": cohort.year,
                "term_number": cohort.term_number,
                "prediction_rows": cohort.records.filter(
                    end_term_mean__isnull=True
                ).count(),
            }
            for cohort in imported_cohorts
        ],
        "prediction_cohort_id": prediction_cohorts[-1].id if prediction_cohorts else None,
        "rejected_count": rejections["count"],
        "rejected_rows": rejections["rows"],
        "rejections_truncated": rejections["count"] > len(rejections["rows"]),
    }
