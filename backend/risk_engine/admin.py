from django.contrib import admin

from .models import RiskAssessment, Student, StudentTermRecord, TermCohort


admin.site.register([Student, StudentTermRecord, TermCohort, RiskAssessment])
