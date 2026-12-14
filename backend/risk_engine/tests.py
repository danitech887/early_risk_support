from datetime import date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from .ml import score_cohort, train_model
from .models import RiskAssessment, Student, StudentTermRecord, TermCohort
from .services import FEATURE_NAMES, record_features


@override_settings(CORS_ALLOWED_ORIGINS=["https://learnerpulse.vercel.app"])
class CORSMiddlewareTests(TestCase):
    def test_allowed_frontend_origin_receives_cors_header(self):
        response = APIClient().get(
            "/api/health/",
            HTTP_ORIGIN="https://learnerpulse.vercel.app",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response["Access-Control-Allow-Origin"],
            "https://learnerpulse.vercel.app",
        )

    def test_unlisted_origin_does_not_receive_cors_header(self):
        response = APIClient().get(
            "/api/health/",
            HTTP_ORIGIN="https://other.example",
        )

        self.assertEqual(response.status_code, 200)
        self.assertNotIn("Access-Control-Allow-Origin", response.headers)

    def test_allowed_frontend_origin_can_preflight_json_posts(self):
        response = APIClient().options(
            "/api/upload/",
            HTTP_ORIGIN="https://learnerpulse.vercel.app",
            HTTP_ACCESS_CONTROL_REQUEST_METHOD="POST",
            HTTP_ACCESS_CONTROL_REQUEST_HEADERS="content-type",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response["Access-Control-Allow-Origin"],
            "https://learnerpulse.vercel.app",
        )
        self.assertIn("POST", response["Access-Control-Allow-Methods"])


class FeatureSnapshotTests(SimpleTestCase):
    def test_feature_snapshot_has_expected_inputs_and_no_end_term_label(self):
        record = SimpleNamespace(
            attendance_rate_midterm=0.8,
            consecutive_absences_max=3,
            prior_term_mean=62.0,
            current_cat_mean=54.0,
            missing_assignments=2,
            failing_learning_areas=1,
            fee_balance_ratio=0.25,
            end_term_mean=42.0,
        )

        features = record_features(record)

        self.assertEqual(tuple(features), FEATURE_NAMES)
        self.assertEqual(features["score_delta"], -8.0)
        self.assertNotIn("end_term_mean", features)

    def test_first_term_missing_prior_result_stays_missing(self):
        record = SimpleNamespace(
            attendance_rate_midterm=0.9,
            consecutive_absences_max=0,
            prior_term_mean=None,
            current_cat_mean=71.0,
            missing_assignments=0,
            failing_learning_areas=0,
            fee_balance_ratio=None,
            end_term_mean=74.0,
        )

        features = record_features(record)

        self.assertIsNone(features["prior_term_mean"])
        self.assertIsNone(features["score_delta"])


class StudentRecordDirectoryTests(TestCase):
    def test_seeded_demo_records_are_visible_until_uploaded_data_exists(self):
        student = Student.objects.create(
            registration_no="DEMO-DIRECTORY-1",
            first_name="Amani",
            surname="Otieno",
            grade="Grade 4",
            stream="A",
            is_demo=True,
        )
        cohort = TermCohort.objects.create(
            year=2025,
            term_number=1,
            first_attendance_date=date(2025, 1, 1),
            cutoff_date=date(2025, 2, 5),
            assessment_date=date(2025, 3, 1),
            is_demo=True,
        )
        StudentTermRecord.objects.create(
            student=student,
            cohort=cohort,
            attendance_rate_midterm=0.8,
            current_cat_mean=65,
            end_term_mean=58,
            features_recorded_at=timezone.now(),
            recorded_at=timezone.now(),
        )

        response = APIClient().get("/api/records/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["count"], 1)
        self.assertEqual(response.data["results"][0]["registration_no"], "DEMO-DIRECTORY-1")

    def test_uploaded_records_are_listed_without_login_and_demo_rows_are_hidden(self):
        student = Student.objects.create(
            registration_no="DIRECTORY-1",
            first_name="Amani",
            surname="Otieno",
            grade="Grade 4",
            stream="A",
            is_demo=False,
        )
        cohort = TermCohort.objects.create(
            year=2026,
            term_number=1,
            first_attendance_date=date(2026, 1, 1),
            cutoff_date=date(2026, 2, 5),
            assessment_date=None,
            is_demo=False,
        )
        StudentTermRecord.objects.create(
            student=student,
            cohort=cohort,
            attendance_rate_midterm=0.8,
            current_cat_mean=65,
            features_recorded_at=timezone.now(),
            recorded_at=timezone.now(),
        )

        response = APIClient().get("/api/records/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["count"], 1)
        self.assertEqual(response.data["results"][0]["registration_no"], "DIRECTORY-1")
        self.assertEqual(response.data["results"][0]["record_type"], "PREDICTION")

    def test_invalid_page_parameters_return_a_clear_error(self):
        response = APIClient().get("/api/records/?page=bad")

        self.assertEqual(response.status_code, 400)
        self.assertIn("whole numbers", response.data["detail"])


class CSVStudentImportTests(TestCase):
    headers = (
        "registration_no,first_name,surname,grade,stream,year,term_number,"
        "first_attendance_date,cutoff_date,features_recorded_at,"
        "attendance_rate_midterm,consecutive_absences_max,prior_term_mean,"
        "current_cat_mean,missing_assignments,failing_learning_areas,"
        "fee_balance_ratio,end_term_mean,assessment_date,recorded_at\n"
    )

    def test_import_saves_historical_labels_and_unlabeled_prediction_rows(self):
        TermCohort.objects.create(
            year=2026,
            term_number=1,
            first_attendance_date=date(2026, 1, 1),
            cutoff_date=date(2026, 2, 5),
            assessment_date=date(2026, 3, 1),
            is_demo=True,
        )
        body = self.headers + (
            "UP-001,Amani,Otieno,Grade 4,A,2026,1,2026-01-01,2026-02-05,"
            "2026-02-05,0.82,1,61,55,1,2,0.2,47,2026-03-01,2026-03-02\n"
            "UP-002,Neema,Kamau,Grade 4,A,2026,1,2026-01-01,2026-02-05,"
            "2026-02-05,0.95,0,72,76,0,0,0.0,,,\n"
        )
        upload = SimpleUploadedFile("learners.csv", body.encode("utf-8"), content_type="text/csv")

        response = APIClient().post("/api/upload/", {"file": upload}, format="multipart")

        self.assertEqual(response.status_code, 200, response.data)
        self.assertEqual(response.data["students"], 2)
        self.assertEqual(response.data["records"], 2)
        self.assertEqual(response.data["cohorts"][0]["prediction_rows"], 1)
        self.assertEqual(response.data["prediction_cohort_id"], response.data["cohorts"][0]["id"])
        self.assertEqual(Student.objects.filter(is_demo=False).count(), 2)
        self.assertEqual(StudentTermRecord.objects.filter(end_term_mean__isnull=True).count(), 1)
        self.assertEqual(TermCohort.objects.filter(year=2026, term_number=1).count(), 2)

    def test_import_accepts_shared_50_day_cutoff_and_iso_timestamps(self):
        body = self.headers + (
            "UP-050,Amani,Otieno,Grade 4,A,2026,1,2026-01-01,2026-02-20,"
            "2026-02-20 23:30:00,0.82,1,61,55,1,2,0.2,47,2026-03-01,"
            "2026-03-02 20:00:00\n"
        )
        upload = SimpleUploadedFile("learners.csv", body.encode("utf-8"), content_type="text/csv")

        response = APIClient().post("/api/upload/", {"file": upload}, format="multipart")

        self.assertEqual(response.status_code, 200, response.data)
        record = StudentTermRecord.objects.get(student__registration_no="UP-050")
        self.assertEqual(record.features_recorded_at.date(), date(2026, 2, 20))
        self.assertEqual(record.recorded_at.date(), date(2026, 3, 2))

    def test_late_feature_snapshot_is_skipped(self):
        body = self.headers + (
            "UP-LATE,Amani,Otieno,Grade 4,A,2026,1,2026-01-01,2026-02-20,"
            "2026-02-21,0.82,1,61,55,1,2,0.2,47,2026-03-01,2026-03-02\n"
        )
        upload = SimpleUploadedFile("late.csv", body.encode("utf-8"), content_type="text/csv")

        response = APIClient().post("/api/upload/", {"file": upload}, format="multipart")

        self.assertEqual(response.status_code, 200, response.data)
        self.assertEqual(response.data["records"], 0)
        self.assertEqual(response.data["rejected_count"], 1)
        self.assertIn(
            "features_recorded_at cannot be after",
            response.data["rejected_rows"][0]["reason"],
        )
        self.assertEqual(Student.objects.count(), 0)

    def test_invalid_rows_are_skipped_while_valid_rows_are_imported(self):
        body = self.headers + (
            "UP-001,Amani,Otieno,Grade 4,A,2026,1,2026-01-01,2026-02-05,"
            "2026-02-05,0.82,1,61,55,1,2,0.2,47,2026-03-01,2026-03-02\n"
            "UP-BAD,Invalid,Row,Grade 4,A,2026,1,2026-01-01,2026-02-06,"
            "2026-02-06,0.82,1,61,55,1,2,0.2,47,2026-03-01,2026-03-02\n"
            "UP-002,Neema,Kamau,Grade 4,A,2026,1,2026-01-01,2026-02-05,"
            "2026-02-05,0.95,0,72,76,0,0,0.0,65,2026-03-01,2026-03-02\n"
        )
        upload = SimpleUploadedFile("mixed.csv", body.encode("utf-8"), content_type="text/csv")

        response = APIClient().post("/api/upload/", {"file": upload}, format="multipart")

        self.assertEqual(response.status_code, 200, response.data)
        self.assertEqual(response.data["records"], 2)
        self.assertEqual(response.data["rejected_count"], 1)
        self.assertEqual(response.data["rejected_rows"][0]["row"], 3)
        self.assertIn("exactly 35 or 50 days", response.data["rejected_rows"][0]["reason"])
        self.assertEqual(Student.objects.filter(is_demo=False).count(), 2)
        self.assertEqual(StudentTermRecord.objects.count(), 2)

    def test_row_without_current_term_signals_is_skipped(self):
        body = self.headers + (
            "UP-NOSIGNAL,No,Signal,Grade 4,A,2026,1,2026-01-01,2026-02-05,"
            "2026-02-05,,0,61,,0,0,,,,\n"
            "UP-VALID,Amani,Otieno,Grade 4,A,2026,1,2026-01-01,2026-02-05,"
            "2026-02-05,0.82,1,61,55,1,2,0.2,,,\n"
        )
        upload = SimpleUploadedFile("signals.csv", body.encode("utf-8"), content_type="text/csv")

        response = APIClient().post("/api/upload/", {"file": upload}, format="multipart")

        self.assertEqual(response.status_code, 200, response.data)
        self.assertEqual(response.data["records"], 1)
        self.assertEqual(response.data["rejected_count"], 1)
        self.assertIn("current-term signal", response.data["rejected_rows"][0]["reason"])
        self.assertEqual(Student.objects.filter(is_demo=False).count(), 1)


class UploadedModelFlowTests(TestCase):
    def test_trains_only_uploaded_labels_and_predicts_unlabeled_target_cohort(self):
        students = [
            Student.objects.create(
                registration_no=f"REAL-{index:03d}",
                first_name=f"Learner{index}",
                surname="Sample",
                grade="Grade 4",
                stream="A",
                is_demo=False,
            )
            for index in range(30)
        ]
        prior_by_student = {}
        for year, term_number in ((2024, 1), (2024, 2), (2024, 3)):
            first_attendance = date(year, {1: 1, 2: 5, 3: 9}[term_number], 1)
            cutoff = first_attendance + timedelta(days=35)
            cohort = TermCohort.objects.create(
                year=year,
                term_number=term_number,
                first_attendance_date=first_attendance,
                cutoff_date=cutoff,
                assessment_date=cutoff + timedelta(days=21),
                is_demo=False,
            )
            for index, student in enumerate(students):
                feature_date = timezone.make_aware(
                    datetime.combine(cutoff, time(12)),
                    timezone.get_current_timezone(),
                )
                end_mark = 42.0 if index < 15 else 72.0
                StudentTermRecord.objects.create(
                    student=student,
                    cohort=cohort,
                    attendance_rate_midterm=0.55 + (index % 10) * 0.04,
                    consecutive_absences_max=index % 5,
                    prior_term_mean=prior_by_student.get(student.id),
                    current_cat_mean=45.0 + index * 1.4,
                    missing_assignments=index % 4,
                    failing_learning_areas=index % 3,
                    fee_balance_ratio=(index % 8) / 10,
                    features_recorded_at=feature_date,
                    end_term_mean=end_mark,
                    recorded_at=timezone.make_aware(
                        datetime.combine(cohort.assessment_date + timedelta(days=1), time(12)),
                        timezone.get_current_timezone(),
                    ),
                )
                prior_by_student[student.id] = end_mark

        demo_student = Student.objects.create(
            registration_no="DEMO-TRAINING",
            first_name="Demo",
            surname="Learner",
            grade="Grade 4",
            is_demo=True,
        )
        demo_cohort = TermCohort.objects.create(
            year=2023,
            term_number=1,
            first_attendance_date=date(2023, 1, 1),
            cutoff_date=date(2023, 2, 5),
            assessment_date=date(2023, 3, 1),
            is_demo=True,
        )
        StudentTermRecord.objects.create(
            student=demo_student,
            cohort=demo_cohort,
            features_recorded_at=timezone.now(),
            end_term_mean=10,
            recorded_at=timezone.now(),
        )

        target_first_attendance = date(2025, 1, 1)
        target_cutoff = target_first_attendance + timedelta(days=35)
        target_cohort = TermCohort.objects.create(
            year=2025,
            term_number=1,
            first_attendance_date=target_first_attendance,
            cutoff_date=target_cutoff,
            assessment_date=None,
            is_demo=False,
        )
        for index, student in enumerate(students):
            StudentTermRecord.objects.create(
                student=student,
                cohort=target_cohort,
                attendance_rate_midterm=0.6 + (index % 8) * 0.04,
                consecutive_absences_max=index % 4,
                prior_term_mean=prior_by_student[student.id],
                current_cat_mean=48.0 + index * 1.3,
                missing_assignments=index % 5,
                failing_learning_areas=index % 3,
                fee_balance_ratio=(index % 7) / 10,
                features_recorded_at=timezone.make_aware(
                    datetime.combine(target_cutoff, time(12)),
                    timezone.get_current_timezone(),
                ),
                end_term_mean=None,
                recorded_at=timezone.make_aware(
                    datetime.combine(target_cutoff, time(12)),
                    timezone.get_current_timezone(),
                ),
            )
        no_signal_student = Student.objects.create(
            registration_no="REAL-NO-SIGNALS",
            first_name="No",
            surname="Signals",
            grade="Grade 4",
            is_demo=False,
        )
        StudentTermRecord.objects.create(
            student=no_signal_student,
            cohort=target_cohort,
            attendance_rate_midterm=None,
            consecutive_absences_max=0,
            prior_term_mean=None,
            current_cat_mean=None,
            missing_assignments=0,
            failing_learning_areas=0,
            fee_balance_ratio=None,
            features_recorded_at=timezone.make_aware(
                datetime.combine(target_cutoff, time(12)),
                timezone.get_current_timezone(),
            ),
            end_term_mean=None,
            recorded_at=timezone.make_aware(
                datetime.combine(target_cutoff, time(12)),
                timezone.get_current_timezone(),
            ),
        )

        with TemporaryDirectory() as artifact_directory:
            model_path = Path(artifact_directory) / "model.txt"
            metadata_path = Path(artifact_directory) / "metadata.json"
            with patch(
                "risk_engine.ml.artifact_paths",
                return_value=(model_path, metadata_path),
            ):
                metadata = train_model()
                scored, unscored_count = score_cohort(target_cohort.id)
                export = APIClient().get(
                    f"/api/cohorts/{target_cohort.id}/predictions.csv"
                )

        self.assertEqual(metadata["training_source"], "uploaded")
        self.assertEqual(metadata["training_examples"], 90)
        self.assertFalse(metadata["demo_data"])
        self.assertEqual(len(scored), 30)
        self.assertEqual(unscored_count, 1)
        self.assertEqual(
            RiskAssessment.objects.filter(record__cohort=target_cohort).count(),
            30,
        )
        self.assertEqual(export.status_code, 200)
        self.assertTrue(export["Content-Disposition"].endswith(".csv\""))
        self.assertIn(b"risk_probability", export.content)
