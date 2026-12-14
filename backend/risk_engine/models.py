from django.db import models
from django.utils import timezone


class Student(models.Model):
    registration_no = models.CharField(max_length=32, unique=True)
    first_name = models.CharField(max_length=60)
    surname = models.CharField(max_length=60)
    grade = models.CharField(max_length=24)
    stream = models.CharField(max_length=8, default="A")
    is_demo = models.BooleanField(default=True)

    class Meta:
        ordering = ["grade", "stream", "surname", "first_name"]

    def __str__(self):
        return f"{self.first_name} {self.surname} ({self.registration_no})"


class TermCohort(models.Model):
    TERM_CHOICES = [(1, "Term 1"), (2, "Term 2"), (3, "Term 3")]

    year = models.PositiveSmallIntegerField()
    term_number = models.PositiveSmallIntegerField(choices=TERM_CHOICES)
    first_attendance_date = models.DateField()
    cutoff_date = models.DateField()
    assessment_date = models.DateField(null=True, blank=True)
    is_demo = models.BooleanField(default=False)

    class Meta:
        ordering = ["year", "term_number"]
        constraints = [
            models.UniqueConstraint(
                fields=["year", "term_number", "is_demo"],
                name="unique_risk_term_cohort_dataset",
            )
        ]

    @property
    def term_label(self):
        return f"Term {self.term_number}"

    @property
    def period(self):
        return self.year, self.term_number

    def __str__(self):
        return f"{self.year} {self.term_label}"


class StudentTermRecord(models.Model):
    student = models.ForeignKey(Student, on_delete=models.CASCADE, related_name="term_records")
    cohort = models.ForeignKey(TermCohort, on_delete=models.CASCADE, related_name="records")
    attendance_rate_midterm = models.FloatField(null=True, blank=True)
    consecutive_absences_max = models.PositiveSmallIntegerField(default=0)
    prior_term_mean = models.FloatField(null=True, blank=True)
    current_cat_mean = models.FloatField(null=True, blank=True)
    missing_assignments = models.PositiveSmallIntegerField(default=0)
    failing_learning_areas = models.PositiveSmallIntegerField(default=0)
    fee_balance_ratio = models.FloatField(null=True, blank=True)
    features_recorded_at = models.DateTimeField(default=timezone.now)
    end_term_mean = models.FloatField(null=True, blank=True)
    recorded_at = models.DateTimeField()

    class Meta:
        ordering = ["cohort__year", "cohort__term_number", "student__registration_no"]
        constraints = [
            models.UniqueConstraint(
                fields=["student", "cohort"],
                name="unique_student_term_record",
            )
        ]


class RiskAssessment(models.Model):
    RISK_LEVELS = [("HIGH", "High"), ("MODERATE", "Moderate"), ("LOW", "Low")]
    FOLLOW_UP_STATUSES = [
        ("PENDING", "Pending"),
        ("PARENT_CONTACTED", "Parent contacted"),
        ("REMEDIAL_ASSIGNED", "Remedial support assigned"),
        ("RESOLVED", "Resolved"),
    ]

    record = models.OneToOneField(
        StudentTermRecord,
        on_delete=models.CASCADE,
        related_name="risk_assessment",
    )
    risk_probability = models.FloatField()
    risk_level = models.CharField(max_length=10, choices=RISK_LEVELS)
    key_drivers = models.JSONField(default=list)
    recommended_support = models.JSONField(default=list)
    intervention_status = models.CharField(
        max_length=24,
        choices=FOLLOW_UP_STATUSES,
        default="PENDING",
    )
    reviewed_by = models.CharField(max_length=120, blank=True)
    assessed_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-risk_probability", "record__student__registration_no"]
