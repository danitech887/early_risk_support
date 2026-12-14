import csv
import io

from django.db import DatabaseError
from django.db.models import Q
from django.http import HttpResponse
from django.shortcuts import get_object_or_404
from rest_framework.permissions import AllowAny
from rest_framework import status
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from .imports import CSVImportError, import_student_csv
from .ml import artifact_paths, load_model, score_cohort, train_model
from .models import RiskAssessment, Student, StudentTermRecord, TermCohort


class HealthView(APIView):
    permission_classes = [AllowAny]
    authentication_classes = []

    def get(self, request):
        try:
            Student.objects.exists()
        except DatabaseError:
            return Response(
                {"status": "unavailable"},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        return Response({"status": "ok"})


def _cohort_data(cohort):
    records = cohort.records.all()
    return {
        "id": cohort.id,
        "year": cohort.year,
        "term_number": cohort.term_number,
        "term_label": cohort.term_label,
        "cutoff_date": cohort.cutoff_date.isoformat(),
        "assessment_date": (
            cohort.assessment_date.isoformat() if cohort.assessment_date else None
        ),
        "student_count": records.count(),
        "labeled_count": records.filter(end_term_mean__isnull=False).count(),
        "prediction_count": records.filter(end_term_mean__isnull=True).count(),
        "failure_count": records.filter(end_term_mean__lt=50).count(),
        "is_demo": cohort.is_demo,
    }


def _assessment_data(assessment):
    record = assessment.record
    student = record.student
    return {
        "id": assessment.id,
        "student": {
            "registration_no": student.registration_no,
            "first_name": student.first_name,
            "surname": student.surname,
            "grade": student.grade,
            "stream": student.stream,
        },
        "cohort": {
            "id": record.cohort_id,
            "year": record.cohort.year,
            "term_label": record.cohort.term_label,
        },
        "risk_probability": assessment.risk_probability,
        "risk_level": assessment.risk_level,
        "key_drivers": assessment.key_drivers,
        "recommended_support": assessment.recommended_support,
        "intervention_status": assessment.intervention_status,
        "reviewed_by": assessment.reviewed_by,
    }


class DashboardView(APIView):
    def get(self, request):
        real_data = Student.objects.filter(is_demo=False).exists()
        dataset_cohorts = TermCohort.objects.filter(is_demo=not real_data)
        prediction_cohorts = dataset_cohorts.filter(
            records__end_term_mean__isnull=True
        ).distinct()
        latest = (
            prediction_cohorts.order_by("-year", "-term_number").first()
            or dataset_cohorts.order_by("-year", "-term_number").first()
        )
        model_path, metadata_path = artifact_paths()
        metadata = None
        if model_path.is_file() and metadata_path.is_file():
            try:
                _, metadata = load_model()
            except RuntimeError as exc:
                return Response({"detail": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)
        student_count = Student.objects.filter(is_demo=not real_data).count()
        return Response({
            "model_available": metadata is not None,
            "model_metadata": metadata,
            "students": student_count,
            "cohort_count": dataset_cohorts.count(),
            "record_count": StudentTermRecord.objects.filter(
                cohort__is_demo=not real_data
            ).count(),
            "demo_data": not real_data,
            "latest_cohort": _cohort_data(latest) if latest else None,
            "real_data": real_data,
        })


class CohortListView(APIView):
    def get(self, request):
        uploaded_data_exists = Student.objects.filter(is_demo=False).exists()
        cohorts = TermCohort.objects.filter(is_demo=not uploaded_data_exists)
        return Response([_cohort_data(cohort) for cohort in cohorts])


class StudentRecordListView(APIView):
    def get(self, request):
        try:
            page = max(1, int(request.query_params.get("page", 1)))
            page_size = min(100, max(1, int(request.query_params.get("page_size", 25))))
        except (TypeError, ValueError):
            return Response(
                {"detail": "page and page_size must be whole numbers."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        uploaded_data_exists = Student.objects.filter(is_demo=False).exists()
        records = StudentTermRecord.objects.filter(
            cohort__is_demo=not uploaded_data_exists,
        ).select_related(
            "student",
            "cohort",
            "risk_assessment",
        ).order_by(
            "-cohort__year",
            "-cohort__term_number",
            "student__registration_no",
        )
        search = request.query_params.get("search", "").strip()
        if search:
            records = records.filter(
                Q(student__registration_no__icontains=search)
                | Q(student__first_name__icontains=search)
                | Q(student__surname__icontains=search)
                | Q(student__grade__icontains=search)
                | Q(student__stream__icontains=search)
            )

        total = records.count()
        start = (page - 1) * page_size
        rows = records[start:start + page_size]
        results = []
        for record in rows:
            cohort = record.cohort
            student = record.student
            results.append({
                "id": record.id,
                "registration_no": student.registration_no,
                "first_name": student.first_name,
                "surname": student.surname,
                "grade": student.grade,
                "stream": student.stream,
                "year": cohort.year,
                "term_label": cohort.term_label,
                "cutoff_date": cohort.cutoff_date.isoformat(),
                "features_recorded_at": record.features_recorded_at.date().isoformat(),
                "attendance_rate_midterm": record.attendance_rate_midterm,
                "consecutive_absences_max": record.consecutive_absences_max,
                "prior_term_mean": record.prior_term_mean,
                "current_cat_mean": record.current_cat_mean,
                "score_delta": (
                    record.current_cat_mean - record.prior_term_mean
                    if record.current_cat_mean is not None
                    and record.prior_term_mean is not None
                    else None
                ),
                "missing_assignments": record.missing_assignments,
                "failing_learning_areas": record.failing_learning_areas,
                "fee_balance_ratio": record.fee_balance_ratio,
                "end_term_mean": record.end_term_mean,
                "assessment_date": (
                    cohort.assessment_date.isoformat() if cohort.assessment_date else None
                ),
                "recorded_at": record.recorded_at.date().isoformat(),
                "record_type": (
                    "PREDICTION"
                    if record.end_term_mean is None
                    else "HISTORICAL LABEL"
                ),
                "risk_probability": (
                    record.risk_assessment.risk_probability
                    if hasattr(record, "risk_assessment")
                    else None
                ),
                "risk_level": (
                    record.risk_assessment.risk_level
                    if hasattr(record, "risk_assessment")
                    else None
                ),
            })
        return Response({
            "count": total,
            "page": page,
            "page_size": page_size,
            "total_pages": (total + page_size - 1) // page_size,
            "results": results,
        })


class CSVUploadView(APIView):
    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        uploaded_file = request.FILES.get("file")
        if uploaded_file is None:
            return Response(
                {"detail": "Choose a CSV file to upload."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        try:
            result = import_student_csv(uploaded_file)
        except CSVImportError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        skipped = result["rejected_count"]
        skipped_detail = f" Skipped {skipped} invalid row(s)." if skipped else ""
        return Response({
            "detail": (
                f"Imported {result['records']} student-term rows for "
                f"{result['students']} students.{skipped_detail}"
            ),
            **result,
        })


class AssessmentListView(APIView):
    def get(self, request):
        cohort_id = request.query_params.get("cohort_id")
        if not cohort_id:
            return Response(
                {"detail": "cohort_id is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        assessments = RiskAssessment.objects.filter(record__cohort_id=cohort_id).select_related(
            "record__student",
            "record__cohort",
        )
        risk_level = request.query_params.get("risk_level")
        if risk_level and risk_level != "ALL":
            assessments = assessments.filter(risk_level=risk_level)
        return Response([_assessment_data(assessment) for assessment in assessments])


class ModelTrainingView(APIView):
    def post(self, request):
        try:
            metadata = train_model()
        except (RuntimeError, ValueError) as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_409_CONFLICT)
        return Response({"detail": "Model trained successfully.", "model_metadata": metadata})


class ScoreCohortView(APIView):
    def post(self, request, cohort_id):
        cohort = get_object_or_404(TermCohort, pk=cohort_id)
        if not cohort.is_demo and not cohort.records.filter(
            end_term_mean__isnull=True
        ).exists():
            return Response(
                {"detail": "Select an uploaded cohort with blank End Term marks to predict."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        try:
            assessments, unscored_count = score_cohort(cohort_id)
        except FileNotFoundError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_409_CONFLICT)
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except RuntimeError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)
        return Response({
            "detail": f"Scored {len(assessments)} students.",
            "count": len(assessments),
            "unscored_count": unscored_count,
            "high_count": sum(item.risk_level == "HIGH" for item in assessments),
            "moderate_count": sum(item.risk_level == "MODERATE" for item in assessments),
        })


class PredictionExportView(APIView):
    def get(self, request, cohort_id):
        cohort = get_object_or_404(TermCohort, pk=cohort_id)
        assessments = RiskAssessment.objects.filter(
            record__cohort=cohort,
        ).select_related("record__student", "record__cohort")
        if not assessments.exists():
            return Response(
                {"detail": "Score this cohort before downloading predictions."},
                status=status.HTTP_404_NOT_FOUND,
            )

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "registration_no",
            "first_name",
            "surname",
            "grade",
            "stream",
            "year",
            "term",
            "cutoff_date",
            "risk_probability",
            "risk_level",
            "key_drivers",
            "recommended_support",
            "intervention_status",
        ])
        for assessment in assessments:
            student = assessment.record.student
            writer.writerow([
                student.registration_no,
                student.first_name,
                student.surname,
                student.grade,
                student.stream,
                cohort.year,
                cohort.term_label,
                cohort.cutoff_date.isoformat(),
                f"{assessment.risk_probability:.6f}",
                assessment.risk_level,
                "; ".join(driver["explanation"] for driver in assessment.key_drivers),
                "; ".join(assessment.recommended_support),
                assessment.intervention_status,
            ])

        response = HttpResponse(output.getvalue(), content_type="text/csv; charset=utf-8")
        response["Content-Disposition"] = (
            f'attachment; filename="risk-predictions-{cohort.year}-term-{cohort.term_number}.csv"'
        )
        return response


class FollowUpView(APIView):
    def patch(self, request, assessment_id):
        assessment = get_object_or_404(RiskAssessment, pk=assessment_id)
        intervention_status = request.data.get("intervention_status")
        valid_statuses = {choice[0] for choice in RiskAssessment.FOLLOW_UP_STATUSES}
        if intervention_status not in valid_statuses:
            return Response(
                {"detail": "Choose a valid follow-up status."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        assessment.intervention_status = intervention_status
        assessment.reviewed_by = str(request.data.get("reviewed_by", "")).strip()[:120]
        assessment.save(update_fields=["intervention_status", "reviewed_by", "assessed_at"])
        return Response(_assessment_data(assessment))
