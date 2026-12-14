from datetime import date, datetime, time, timedelta

import numpy as np
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils import timezone

from risk_engine.models import Student, StudentTermRecord, TermCohort


FIRST_NAMES = [
    "Amani", "Baraka", "Chao", "Doto", "Esha", "Faraji", "Halima", "Imani",
    "Juma", "Kito", "Lela", "Malaika", "Neema", "Pendo", "Rehema", "Sefu",
]
SURNAMES = [
    "Achieng", "Barasa", "Chumo", "Dawson", "Eliud", "Furaha", "Githinji",
    "Hassan", "Ismail", "Jelimo", "Kamau", "Limo", "Mboya", "Njoroge",
    "Otieno", "Wanjiku",
]


def _clip(value, lower, upper):
    return float(np.clip(value, lower, upper))


def _term_start(year, term_number):
    month = {1: 1, 2: 5, 3: 9}[term_number]
    return date(year, month, 10)


class Command(BaseCommand):
    help = "Create a clearly synthetic, temporally ordered training dataset."

    def add_arguments(self, parser):
        parser.add_argument("--students", type=int, default=120)
        parser.add_argument("--cohorts", type=int, default=12)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--reset", action="store_true")

    @transaction.atomic
    def handle(self, *args, **options):
        student_count = options["students"]
        cohort_count = options["cohorts"]
        if student_count < 40 or cohort_count < 3:
            raise CommandError("Generate at least 40 students across 3 cohorts.")
        if cohort_count > 15:
            raise CommandError("Generate no more than 15 cohorts per demo dataset.")

        demo_students = Student.objects.filter(is_demo=True)
        if demo_students.exists() and not options["reset"]:
            raise CommandError(
                "Synthetic records already exist. Use --reset to replace only demo records."
            )
        if options["reset"]:
            demo_students.delete()
            TermCohort.objects.filter(is_demo=True).delete()

        rng = np.random.default_rng(options["seed"])
        students = []
        vulnerability = {}
        ability = {}
        for index in range(student_count):
            student = Student(
                registration_no=f"DEMO-{index + 1:04d}",
                first_name=FIRST_NAMES[index % len(FIRST_NAMES)],
                surname=f"{SURNAMES[(index * 7) % len(SURNAMES)]}-{index + 1:03d}",
                grade=f"Grade {4 + index % 3}",
                stream=chr(ord("A") + (index // 3) % 3),
                is_demo=True,
            )
            students.append(student)
            vulnerability[student.registration_no] = float(rng.normal(0, 0.9))
            ability[student.registration_no] = float(rng.normal(69, 9))
        Student.objects.bulk_create(students, batch_size=500)
        students = list(Student.objects.filter(is_demo=True).order_by("registration_no"))

        periods = [
            (year, term_number)
            for year in range(2023, 2028)
            for term_number in (1, 2, 3)
        ][:cohort_count]
        previous_marks = {}
        total_records = 0
        for year, term_number in periods:
            first_attendance = _term_start(year, term_number)
            cutoff_date = first_attendance + timedelta(days=35)
            assessment_date = cutoff_date + timedelta(days=21)
            cohort = TermCohort.objects.create(
                year=year,
                term_number=term_number,
                first_attendance_date=first_attendance,
                cutoff_date=cutoff_date,
                assessment_date=assessment_date,
                is_demo=True,
            )
            records = []
            for student in students:
                reg_no = student.registration_no
                learner_need = vulnerability[reg_no]
                attendance_rate = _clip(
                    0.93 - max(0, learner_need) * 0.12 + rng.normal(0, 0.075),
                    0.38,
                    1.0,
                )
                consecutive_absences = int(np.clip(
                    rng.poisson(0.5 + max(0, learner_need) * 1.15 + (1 - attendance_rate) * 4),
                    0,
                    10,
                ))
                prior_mean = previous_marks.get(reg_no)
                current_cat_mean = _clip(
                    ability[reg_no]
                    - learner_need * 5.5
                    + (attendance_rate - 0.85) * 18
                    + rng.normal(0, 9),
                    18,
                    98,
                )
                missing_assignments = int(np.clip(
                    rng.poisson(0.35 + max(0, learner_need) * 0.7 + (1 - attendance_rate) * 2),
                    0,
                    8,
                ))
                failure_area_probability = _clip(
                    0.08 + max(0, 58 - current_cat_mean) / 75 + max(0, learner_need) * 0.08,
                    0.03,
                    0.82,
                )
                failing_areas = int(rng.binomial(6, failure_area_probability))
                fee_ratio = _clip(rng.beta(2.2, 4.5) + max(0, learner_need) * 0.035, 0, 1)
                score_delta = current_cat_mean - prior_mean if prior_mean is not None else 0
                risk_signal = (
                    (1 - attendance_rate) * 100 * 0.29
                    + max(0, 62 - current_cat_mean) * 0.38
                    + max(0, 58 - (prior_mean or 58)) * 0.12
                    + consecutive_absences * 1.7
                    + missing_assignments * 2.5
                    + failing_areas * 3.2
                    + fee_ratio * 5
                    - score_delta * 0.035
                )
                failure_probability = 1 / (1 + np.exp(-((risk_signal - 31) / 10)))
                failed = rng.random() < failure_probability
                end_term_mean = (
                    _clip(42 - max(0, risk_signal - 35) * 0.08 + rng.normal(0, 7), 15, 49)
                    if failed
                    else _clip(68 - max(0, risk_signal - 40) * 0.12 + rng.normal(0, 11), 50, 98)
                )
                recorded_date = assessment_date + timedelta(days=1)
                recorded_at = timezone.make_aware(
                    datetime.combine(recorded_date, time(12, 0)),
                    timezone.get_current_timezone(),
                )
                records.append(StudentTermRecord(
                    student=student,
                    cohort=cohort,
                    attendance_rate_midterm=attendance_rate,
                    consecutive_absences_max=consecutive_absences,
                    prior_term_mean=prior_mean,
                    current_cat_mean=current_cat_mean,
                    missing_assignments=missing_assignments,
                    failing_learning_areas=failing_areas,
                    fee_balance_ratio=fee_ratio,
                    features_recorded_at=timezone.make_aware(
                        datetime.combine(cutoff_date, time(12, 0)),
                        timezone.get_current_timezone(),
                    ),
                    end_term_mean=end_term_mean,
                    recorded_at=recorded_at,
                ))
                previous_marks[reg_no] = end_term_mean
            StudentTermRecord.objects.bulk_create(records, batch_size=500)
            total_records += len(records)

        self.stdout.write(self.style.SUCCESS(
            f"Created {student_count} synthetic students, {cohort_count} cohorts, "
            f"and {total_records} student-term records (seed {options['seed']})."
        ))
