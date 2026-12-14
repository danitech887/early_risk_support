# LearnerPulse

LearnerPulse is an independent Django + React application for identifying
students who may need academic support. It uses SQLite locally and PostgreSQL
on Render, and does not depend on or access data from another application.
Locally, the frontend opens at `http://127.0.0.1:5174`.

The generated dataset is explicitly synthetic: 120 fictional learners across
12 ordered term cohorts (1,440 student-term records). The seeded outcome is
academic failure, defined as a mean End Term mark below 50. It does not train
or claim to predict dropout. Use this dataset only to exercise the application
and model pipeline, not to make decisions about real learners.

## Run locally (Windows PowerShell)

In the first terminal, from the repository root:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
pip install -r requirements.txt
python manage.py migrate
python manage.py generate_demo_data
python manage.py train_risk_model
python manage.py runserver 127.0.0.1:8002
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5174`. The frontend proxies API requests to the local
Django server. `generate_demo_data` uses seed 42 and is repeatable; use
`python manage.py generate_demo_data --reset` to replace only generated demo
learners and cohorts. Training can also be started from the dashboard.

The trainer uses earlier cohorts for fitting, the penultimate cohort for
threshold selection, and the latest cohort for temporal holdout evaluation.
Its LightGBM model and evaluation metadata are saved under
`backend/ml_artifacts/`; the database and model artifacts are local generated
files and are ignored by Git.

## Upload, train, and predict from student data

1. Download the CSV template and prepare one row per learner per term. The
   importer accepts UTF-8 CSV files up to 25 MB.
2. Include at least three historical cohorts with actual End Term marks,
   followed by a later prediction cohort. In prediction rows, leave
   `end_term_mean`, `assessment_date`, and `recorded_at` blank.
3. In **Student records**, upload the CSV and review the imported rows. Then
   open **Train & score** to train using eligible uploaded historical cohorts
   only (never mixed with synthetic sample data), and score the later cohort.
4. Use **Download predictions** to export risk levels, probabilities, top
   explanation drivers, suggested supports, and follow-up status as CSV.

Uploads require the feature columns shown in the template; this app does not
automatically extract these eight features from arbitrary school exports or
individual raw attendance/mark rows. Prepare one mid-term feature snapshot per
learner and term before uploading.

Historical labels must be both assessed and recorded strictly after their
cohort's feature cutoff. Uploaded cohorts may use a 35-day or 50-day cutoff;
all rows in a term must share the same first-attendance and cutoff dates.
`features_recorded_at` cannot be after the cutoff, keeping post-cutoff
information out of training features. ISO timestamps are accepted for
`features_recorded_at` and `recorded_at`. The three temporal splits each need
at least 10 records for validation/holdout (and 20 for training), with both
pass and failure examples in every split. Invalid individual rows are skipped
while eligible rows are imported; the upload report lists row numbers and
reasons for up to 100 skipped rows. Missing headers, unreadable files, and
insufficient training data still produce a visible error. Synthetic demo model
artifacts are not used to score uploaded real records.

CSV columns (use the template's exact header names):

- Identity and cohort: `registration_no`, `first_name`, `surname`, `grade`,
  `stream`, `year`, `term_number` (1, 2, or 3).
- Dates: `first_attendance_date`, `cutoff_date`, `features_recorded_at`, all
  formatted `YYYY-MM-DD`; labeled rows also require `assessment_date` and
  `recorded_at`, both after the cutoff.
- Mid-term features: `attendance_rate_midterm` from 0 to 1;
  `consecutive_absences_max`; `prior_term_mean` and `current_cat_mean` from
  0 to 100; `missing_assignments`; `failing_learning_areas`;
  `fee_balance_ratio` from 0 to 1. Leave a genuinely unavailable score/rate
  blank. Count columns must contain a whole number; enter 0 when the count is
  known to be zero.
- Outcome: `end_term_mean` from 0 to 100 for historical rows. Leave the outcome
  and both outcome dates blank for prediction rows.

Only import records you are authorized to process. Uploaded data is stored in
the app's database and should be handled as sensitive student information.
Risk predictions are estimates to support human review, never a diagnosis or
basis for punishment. This app has no login or access control: anyone who can
reach it can view, upload, change, or download its data. Keep real student
information off any public deployment.

## Deploy the backend to Render

The [Render Blueprint](./render.yaml) creates a free Django API service with a
PostgreSQL connection supplied through `DATABASE_URL`. Set that variable in
Render to the database's **Internal Database URL**; never commit the URL or its
credentials. Model artifacts are stored under `/tmp/ml_artifacts`, which is
ephemeral on the free instance. The blueprint runs migrations and
`prepare_demo_project` at service startup; the latter seeds the synthetic data
in PostgreSQL and trains the model when its files are missing. The data remains
in PostgreSQL, but the model may need to be retrained after a restart or deploy.
In production, the frontend calls the Render API directly and Django allows
requests from `https://learnerpulse.vercel.app` through CORS. Locally, Vite
continues to proxy `/api/` requests to Django on port 8002.

1. Push this repository to GitHub and create a Render Blueprint deployment from
   the repository root. Render generates `SECRET_KEY` and sets the
   temporary model-artifact path. Set `DATABASE_URL` to the PostgreSQL Internal
   Database URL in the Render dashboard.
2. Set `ALLOWED_HOSTS` to the exact Render service hostname (without scheme).
   `CORS_ALLOWED_ORIGINS` must contain the frontend's exact HTTPS origin.
3. Create a Vercel project with the root directory set to `frontend`. The
   production frontend calls the Render API directly; local development keeps
   using Vite's `/api/` proxy.

The Render and Vercel deployment is publicly reachable and has no login,
authentication, or authorization. Use it only with the fictional sample data;
do not upload real or identifiable student records. Restrict network access or
add appropriate access controls before using sensitive data. Treat risk
estimates as prompts for supportive human review, never as diagnoses or a
basis for punishment.
