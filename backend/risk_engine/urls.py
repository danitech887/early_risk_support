from django.urls import path

from .views import (
    AssessmentListView,
    CohortListView,
    CSVUploadView,
    DashboardView,
    FollowUpView,
    HealthView,
    ModelTrainingView,
    PredictionExportView,
    ScoreCohortView,
    StudentRecordListView,
)


urlpatterns = [
    path("health/", HealthView.as_view(), name="health"),
    path("dashboard/", DashboardView.as_view(), name="dashboard"),
    path("cohorts/", CohortListView.as_view(), name="cohorts"),
    path("records/", StudentRecordListView.as_view(), name="student-records"),
    path("upload/", CSVUploadView.as_view(), name="csv-upload"),
    path("assessments/", AssessmentListView.as_view(), name="assessments"),
    path("model/train/", ModelTrainingView.as_view(), name="model-train"),
    path("cohorts/<int:cohort_id>/score/", ScoreCohortView.as_view(), name="cohort-score"),
    path(
        "cohorts/<int:cohort_id>/predictions.csv",
        PredictionExportView.as_view(),
        name="prediction-export",
    ),
    path("assessments/<int:assessment_id>/follow-up/", FollowUpView.as_view(), name="follow-up"),
]
