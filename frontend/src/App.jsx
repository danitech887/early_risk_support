import { useCallback, useEffect, useMemo, useState } from 'react';

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  (import.meta.env.PROD ? 'https://learnerpulse.onrender.com' : '')
).replace(/\/+$/, '');
const apiUrl = (path) => `${API_BASE_URL}${path}`;

const readApiError = async (response, fallback) => {
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    try {
      const data = await response.json();
      return data.detail || fallback;
    } catch {
      return `The API returned invalid JSON (HTTP ${response.status}).`;
    }
  }

  return `The API returned HTTP ${response.status} with a non-JSON response. Check the standalone API address; locally, Django should run on port 8002.`;
};

const request = async (url, options = {}) => {
  const isFormData = typeof FormData !== 'undefined' && options.body instanceof FormData;
  let response;
  try {
    response = await fetch(apiUrl(url), {
      ...options,
      headers: {
        ...(!isFormData ? { 'Content-Type': 'application/json' } : {}),
        ...(options.headers || {}),
      },
    });
  } catch {
    throw new Error('Cannot reach the standalone risk API. Start Django on port 8002 and check the API proxy address.');
  }

  const contentType = response.headers.get('content-type') || '';
  if (!contentType.includes('application/json')) {
    throw new Error(await readApiError(response, 'The request could not be completed.'));
  }

  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error(`The API returned invalid JSON (HTTP ${response.status}).`);
  }
  if (!response.ok) {
    const error = new Error(data.detail || 'The request could not be completed.');
    error.status = response.status;
    throw error;
  }
  return data;
};

const percentage = (value) => `${Math.round((value || 0) * 100)}%`;

function Icon({ children }) {
  return <span className="icon" aria-hidden="true">{children}</span>;
}

export default function App() {
  const [dashboard, setDashboard] = useState(null);
  const [cohorts, setCohorts] = useState([]);
  const [cohortId, setCohortId] = useState('');
  const [assessments, setAssessments] = useState([]);
  const [riskFilter, setRiskFilter] = useState('ALL');
  const [search, setSearch] = useState('');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [uploadFile, setUploadFile] = useState(null);
  const [uploadReport, setUploadReport] = useState(null);
  const [activeView, setActiveView] = useState('records');
  const [recordRows, setRecordRows] = useState([]);
  const [recordCount, setRecordCount] = useState(0);
  const [recordPage, setRecordPage] = useState(1);
  const [recordTotalPages, setRecordTotalPages] = useState(1);
  const [recordSearch, setRecordSearch] = useState('');
  const [recordsLoading, setRecordsLoading] = useState(false);

  const selectedCohort = cohorts.find((cohort) => String(cohort.id) === String(cohortId));
  const handleRequestError = useCallback((requestError) => setError(requestError.message), []);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [summary, cohortRows] = await Promise.all([
        request('/api/dashboard/'),
        request('/api/cohorts/'),
      ]);
      setDashboard(summary);
      setCohorts(cohortRows);
      setCohortId((current) => {
        if (current && cohortRows.some((cohort) => String(cohort.id) === String(current))) return current;
        return String(summary.latest_cohort?.id || cohortRows.at(-1)?.id || '');
      });
    } catch (requestError) {
      handleRequestError(requestError);
    } finally {
      setLoading(false);
    }
  }, [handleRequestError]);

  const loadAssessments = useCallback(async (requestedCohortId = cohortId) => {
    const selectedCohortId = requestedCohortId;
    if (!selectedCohortId) {
      setAssessments([]);
      return;
    }
    try {
      const rows = await request(`/api/assessments/?cohort_id=${selectedCohortId}`);
      setAssessments(rows);
    } catch (requestError) {
      handleRequestError(requestError);
    }
  }, [cohortId, handleRequestError]);

  const loadRecords = useCallback(async (page, searchValue) => {
    setRecordsLoading(true);
    try {
      const params = new URLSearchParams({
        page: String(page),
        page_size: '25',
        search: searchValue,
      });
      const data = await request(`/api/records/?${params.toString()}`);
      setRecordRows(data.results);
      setRecordCount(data.count);
      setRecordPage(data.page);
      setRecordTotalPages(data.total_pages);
    } catch (requestError) {
      handleRequestError(requestError);
    } finally {
      setRecordsLoading(false);
    }
  }, [handleRequestError]);

  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => { loadAssessments(); }, [loadAssessments]);
  useEffect(() => {
    if (activeView === 'records') loadRecords(recordPage, recordSearch);
  }, [activeView, loadRecords, recordPage, recordSearch]);

  const visibleAssessments = useMemo(() => {
    const query = search.trim().toLowerCase();
    return assessments.filter((assessment) => {
      const matchesRisk = riskFilter === 'ALL' || assessment.risk_level === riskFilter;
      const student = assessment.student;
      const matchesSearch = !query || [
        student.first_name,
        student.surname,
        student.registration_no,
        student.grade,
        student.stream,
      ].join(' ').toLowerCase().includes(query);
      return matchesRisk && matchesSearch;
    });
  }, [assessments, riskFilter, search]);

  const train = async () => {
    if (!dashboard?.real_data) {
      setError('Upload your historical CSV records from Student records before training a model.');
      return;
    }
    setBusy('train');
    setError('');
    setNotice('');
    try {
      const result = await request('/api/model/train/', { method: 'POST', body: '{}' });
      setNotice(result.detail);
      await refresh();
    } catch (requestError) {
      handleRequestError(requestError);
    } finally {
      setBusy('');
    }
  };

  const uploadDataset = async (event) => {
    event.preventDefault();
    if (!uploadFile) return;
    setBusy('upload');
    setError('');
    setNotice('');
    setUploadReport(null);
    const formData = new FormData();
    formData.append('file', uploadFile);
    try {
      const imported = await request('/api/upload/', { method: 'POST', body: formData });
      setUploadReport({
        count: imported.rejected_count || 0,
        rows: imported.rejected_rows || [],
        truncated: imported.rejections_truncated,
      });
      setUploadFile(null);
      setActiveView('records');
      setRecordSearch('');
      setRecordPage(1);
      const fileInput = document.getElementById('student-csv-file');
      if (fileInput) fileInput.value = '';
      await refresh();
      if (imported.prediction_cohort_id) setCohortId(String(imported.prediction_cohort_id));
      await loadRecords(1, '');
      if (imported.records === 0) {
        setNotice('No valid rows were imported. Review the skipped-row report and correct the CSV before uploading again.');
      } else {
        setNotice(
          `${imported.detail} Review the records, then continue to Train & score. `
          + (imported.prediction_cohort_id
            ? 'A prediction cohort is included.'
            : 'This file contains labeled history only; upload a later cohort with End Term fields blank to generate predictions.'),
        );
      }
    } catch (requestError) {
      handleRequestError(requestError);
    } finally {
      setBusy('');
    }
  };

  const score = () => scoreCohort(cohortId);

  const downloadPredictions = async () => {
    if (!cohortId) return;
    setError('');
    try {
      const response = await fetch(apiUrl(`/api/cohorts/${cohortId}/predictions.csv`));
      if (!response.ok) {
        throw new Error(await readApiError(response, 'Could not download the prediction report.'));
      }
      const blob = await response.blob();
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = objectUrl;
      link.download = `risk-predictions-${selectedCohort?.year}-term-${selectedCohort?.term_number}.csv`;
      link.click();
      URL.revokeObjectURL(objectUrl);
    } catch (requestError) {
      handleRequestError(requestError);
    }
  };

  const scoreCohort = async (targetCohortId) => {
    if (!targetCohortId) return;
    setBusy('score');
    setError('');
    setNotice('');
    try {
      const result = await request(`/api/cohorts/${targetCohortId}/score/`, {
        method: 'POST',
        body: '{}',
      });
      setNotice(
        `${result.detail} ${result.high_count} high risk, ${result.moderate_count} moderate risk, `
        + `${result.unscored_count} without enough current-term signals.`,
      );
      await loadAssessments(targetCohortId);
    } catch (requestError) {
      handleRequestError(requestError);
    } finally {
      setBusy('');
    }
  };

  const updateFollowUp = async (assessmentId, intervention_status) => {
    setError('');
    try {
      const updated = await request(`/api/assessments/${assessmentId}/follow-up/`, {
        method: 'PATCH',
        body: JSON.stringify({ intervention_status, reviewed_by: 'School staff' }),
      });
      setAssessments((previous) => previous.map((item) => item.id === assessmentId ? updated : item));
    } catch (requestError) {
      handleRequestError(requestError);
    }
  };

  const highCount = assessments.filter((item) => item.risk_level === 'HIGH').length;
  const moderateCount = assessments.filter((item) => item.risk_level === 'MODERATE').length;
  const flaggedCount = highCount + moderateCount;
  const model = dashboard?.model_metadata;
  const canScoreSelectedCohort = dashboard?.real_data
    ? Boolean(
      dashboard.model_available
      && !model?.demo_data
      && selectedCohort
      && !selectedCohort.is_demo
      && selectedCohort.prediction_count > 0,
    )
    : Boolean(dashboard?.model_available && selectedCohort?.is_demo);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">L</span>
          <span><strong>LearnerPulse</strong><small>STUDENT SUPPORT</small></span>
        </div>
        <nav className="side-nav" aria-label="Main navigation">
          <button
            type="button"
            className={`side-link ${activeView === 'records' ? 'active' : ''}`}
            onClick={() => setActiveView('records')}
          >
            <Icon>▤</Icon> Student records
          </button>
          <button
            type="button"
            className={`side-link ${activeView === 'overview' ? 'active' : ''}`}
            onClick={() => setActiveView('overview')}
          >
            <Icon>▦</Icon> Train &amp; score
          </button>
        </nav>
        <div className="sidebar-bottom">
          <div className="demo-label"><span /> {dashboard?.real_data ? 'UPLOADED DATA' : 'DEMO DATA'}</div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">LearnerPulse <span>/</span> {activeView === 'records' ? 'Student records' : 'Train & score'}</div>
          <div className="topbar-right">
            <span className={dashboard?.real_data ? 'upload-data-pill' : 'demo-pill'}>
              {dashboard?.real_data ? 'UPLOADED DATA' : 'DEMO DATA'}
            </span>
          </div>
        </header>

        <div className="page-content">
          {error && <div className="feedback error" role="alert">{error}</div>}
          {notice && <div className="feedback success" role="status">{notice}</div>}
          {activeView === 'overview' ? (
            <div id="workflow">
          <section className="page-heading">
            <div>
              <h1>Train &amp; score</h1>
              <p className="subtitle">Follow the steps to train on your uploaded data and score a cohort.</p>
            </div>
            <button className="button button-outline" onClick={refresh} disabled={loading}>
              Refresh
            </button>
          </section>

          <section className="workflow-steps" aria-label="Training steps">
            <div className={dashboard?.real_data ? 'workflow-step complete' : 'workflow-step current'}>
              <span>1</span>
              <div><strong>Upload data</strong><small>{dashboard?.real_data ? 'Dataset imported' : 'Start in Student records'}</small></div>
              <button className="button button-outline" onClick={() => setActiveView('records')}>Student records</button>
            </div>
            <div className={`workflow-step ${model && !model.demo_data ? 'complete' : dashboard?.real_data ? 'current' : ''}`}>
              <span>2</span>
              <div><strong>Train model</strong><small>{model && !model.demo_data ? 'Uploaded data model ready' : 'Train using uploaded historical cohorts'}</small></div>
            </div>
            <div className={`workflow-step ${assessments.length ? 'complete' : model && !model.demo_data ? 'current' : ''}`}>
              <span>3</span>
              <div><strong>Score cohort</strong><small>{assessments.length ? 'Risk results available' : 'Score the prediction cohort'}</small></div>
            </div>
          </section>

          <section className="stat-grid" aria-label="Dataset summary">
            <article className="stat-card">
              <div className="stat-top"><span>{dashboard?.real_data ? 'Uploaded learners' : 'Demo learners'}</span><span className="stat-icon blue">♙</span></div>
              <strong>{loading ? '—' : dashboard?.students ?? 0}</strong>
            </article>
            <article className="stat-card">
              <div className="stat-top"><span>Historical cohorts</span><span className="stat-icon violet">▤</span></div>
              <strong>{loading ? '—' : dashboard?.cohort_count ?? 0}</strong>
            </article>
            <article className="stat-card">
              <div className="stat-top"><span>High risk</span><span className="stat-icon red">↗</span></div>
              <strong>{assessments.length ? highCount : '—'}</strong>
            </article>
            <article className="stat-card">
              <div className="stat-top"><span>Need follow-up</span><span className="stat-icon amber">◎</span></div>
              <strong>{assessments.length ? flaggedCount : '—'}</strong>
            </article>
          </section>

          <section className="model-panel">
            <div className="model-copy">
              <div className="panel-title-row">
                <span className={`model-indicator ${dashboard?.model_available ? 'ready' : ''}`} />
                <h2>
                  {dashboard?.model_available
                    ? (model?.demo_data ? 'Sample model ready' : 'Uploaded-data model ready')
                    : 'Train your uploaded-data model'}
                </h2>
                <span className="model-type">LIGHTGBM · SHAP</span>
              </div>
              <p>
                {model
                  ? `Trained on ${model.training_examples.toLocaleString()} labelled ${model.demo_data ? 'synthetic demo' : 'uploaded'} student-term records with time-ordered validation.`
                  : dashboard?.real_data
                    ? 'Upload at least three eligible labeled cohorts to train.'
                    : 'Upload your CSV in Student records to begin training.'}
              </p>
              {model && (
                <div className="model-metrics">
                  <span><small>Holdout recall</small><strong>{percentage(model.holdout_recall)}</strong></span>
                  <span><small>Holdout precision</small><strong>{percentage(model.holdout_precision)}</strong></span>
                  <span><small>Threshold</small><strong>{Number(model.threshold).toFixed(2)}</strong></span>
                  <span><small>Training cohorts</small><strong>{model.training_cohorts.length}</strong></span>
                </div>
              )}
            </div>
            <button className="button button-primary" onClick={train} disabled={!dashboard?.real_data || busy !== '' || loading}>
              {busy === 'train' ? <><span className="spinner" /> Training…</> : <><Icon>✦</Icon> {model && !model.demo_data ? 'Retrain uploaded model' : 'Train uploaded model'}</>}
            </button>
          </section>

          <section className="cohort-panel" aria-label="Score cohort">
            <div>
              <h2>Step 3 · Score a cohort</h2>
              <p>
                {dashboard?.real_data && !model?.demo_data
                  ? (cohorts.some((cohort) => !cohort.is_demo && cohort.prediction_count > 0)
                    ? 'Choose an uploaded cohort with blank End Term results.'
                    : 'Upload a later cohort with blank End Term results to generate predictions.')
                  : 'Train your uploaded-data model first.'}
              </p>
            </div>
            <div className="cohort-actions">
              <label className="select-wrap">
                <span className="sr-only">Select cohort</span>
                <select value={cohortId} onChange={(event) => setCohortId(event.target.value)}>
                  {cohorts.map((cohort) => (
                    <option key={cohort.id} value={cohort.id}>
                      {cohort.year} · {cohort.term_label} · {cohort.student_count} learners
                      {cohort.prediction_count > 0 ? ` · ${cohort.prediction_count} to predict` : ''}
                      {cohort.is_demo ? ' · demo' : ''}
                    </option>
                  ))}
                </select>
              </label>
              <div className="cutoff-note">
                {selectedCohort ? `Feature cutoff · ${selectedCohort.cutoff_date}` : 'No cohorts loaded'}
              </div>
              <button
                className="button button-dark"
                onClick={score}
                disabled={!canScoreSelectedCohort || busy !== ''}
              >
                {busy === 'score' ? <><span className="spinner" /> Scoring…</> : 'Score cohort'}
              </button>
              {assessments.length > 0 && (
                <button className="button button-outline" onClick={downloadPredictions}>
                  Download predictions
                </button>
              )}
            </div>
          </section>

          <section className="student-section" id="students">
            <div className="section-heading">
              <div>
                <h2>Student support queue</h2>
                <p>{selectedCohort ? `${selectedCohort.year} · ${selectedCohort.term_label}` : 'Score a cohort to view assessments'}</p>
              </div>
              <div className="table-controls">
                <label className="filter-select">
                  <span className="sr-only">Filter by risk</span>
                  <select value={riskFilter} onChange={(event) => setRiskFilter(event.target.value)}>
                    <option value="ALL">All risk levels</option>
                    <option value="HIGH">High risk</option>
                    <option value="MODERATE">Moderate risk</option>
                    <option value="LOW">Low risk</option>
                  </select>
                </label>
                <input
                  type="search"
                  placeholder="Search learner…"
                  value={search}
                  onChange={(event) => setSearch(event.target.value)}
                  aria-label="Search learners"
                />
              </div>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>LEARNER</th><th>RISK ESTIMATE</th><th>MAIN SIGNALS</th><th>SUGGESTED SUPPORT</th><th>FOLLOW-UP</th></tr>
                </thead>
                <tbody>
                  {visibleAssessments.map((assessment) => (
                    <tr key={assessment.id}>
                      <td>
                        <div className="learner-name">{assessment.student.first_name} {assessment.student.surname}</div>
                        <div className="learner-meta">{assessment.student.registration_no} · {assessment.student.grade} {assessment.student.stream}</div>
                      </td>
                      <td>
                        <span className={`risk-badge ${assessment.risk_level.toLowerCase()}`}>{assessment.risk_level}</span>
                        <div className="risk-percent">{percentage(assessment.risk_probability)} estimated</div>
                      </td>
                      <td>
                        {assessment.key_drivers.length ? (
                          <ul className="driver-list">
                            {assessment.key_drivers.map((driver) => (
                              <li key={driver.feature}><strong>{driver.label}</strong><span>{driver.explanation}</span></li>
                            ))}
                          </ul>
                        ) : <span className="muted">No strong positive signal identified.</span>}
                      </td>
                      <td>
                        {assessment.recommended_support.length ? (
                          <ul className="support-list">{assessment.recommended_support.map((item) => <li key={item}>{item}</li>)}</ul>
                        ) : <span className="muted">Continue routine check-ins.</span>}
                      </td>
                      <td>
                        <select
                          className="follow-up-select"
                          aria-label={`Follow-up for ${assessment.student.first_name} ${assessment.student.surname}`}
                          value={assessment.intervention_status}
                          onChange={(event) => updateFollowUp(assessment.id, event.target.value)}
                        >
                          <option value="PENDING">Pending</option>
                          <option value="PARENT_CONTACTED">Parent contacted</option>
                          <option value="REMEDIAL_ASSIGNED">Remedial assigned</option>
                          <option value="RESOLVED">Resolved</option>
                        </select>
                        {assessment.reviewed_by && <small className="reviewed-by">Reviewed by {assessment.reviewed_by}</small>}
                      </td>
                    </tr>
                  ))}
                  {!visibleAssessments.length && (
                    <tr><td className="empty-row" colSpan="5">
                      {assessments.length
                        ? 'No learners match the current filters.'
                        : 'No risk scores for this cohort yet. Train the model, then score the selected cohort.'}
                    </td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <footer className="page-footer">
            {dashboard?.record_count?.toLocaleString() || 0} student-term rows
          </footer>
            </div>
          ) : (
            <section className="records-directory" id="records">
              <div className="page-heading">
                <div>
                  <h1>Student records</h1>
                  <p className="subtitle">
                    {recordCount.toLocaleString()} {dashboard?.real_data ? 'uploaded' : 'sample'} rows
                  </p>
                </div>
                <input
                  type="search"
                  placeholder="Search students"
                  value={recordSearch}
                  onChange={(event) => {
                    setRecordSearch(event.target.value);
                    setRecordPage(1);
                  }}
                  aria-label="Search uploaded student records"
                />
              </div>
              <section className="upload-panel" aria-label="Upload student data">
                <div className="upload-intro">
                  <span className="upload-icon">1</span>
                  <div>
                    <h2>Step 1 · Upload a dataset</h2>
                    <p>Import your CSV first. You can review these records before training.</p>
                  </div>
                </div>
                <form className="upload-controls" onSubmit={uploadDataset}>
                  <label className="file-picker" htmlFor="student-csv-file">
                    <span>{uploadFile ? uploadFile.name : 'Choose CSV file'}</span>
                    <input
                      id="student-csv-file"
                      type="file"
                      accept=".csv,text/csv"
                      onChange={(event) => {
                        setUploadFile(event.target.files?.[0] || null);
                        setUploadReport(null);
                      }}
                    />
                  </label>
                  <button className="button button-primary" type="submit" disabled={!uploadFile || busy !== ''}>
                    {busy === 'upload' ? <><span className="spinner" /> Uploading…</> : 'Upload dataset'}
                  </button>
                </form>
                <p className="upload-help">
                  Keep one shared start and cutoff per term (35 or 50 days); feature dates must not pass the cutoff.
                  Add a later cohort with blank End Term fields to generate predictions.
                  {' '}<a className="template-link" href="/student-risk-upload-template.csv" download>Download template</a>
                </p>
                {uploadReport?.count > 0 && (
                  <details className="upload-rejections">
                    <summary>
                      Skipped {uploadReport.count} invalid row{uploadReport.count === 1 ? '' : 's'} — view reasons
                    </summary>
                    <ul>
                      {uploadReport.rows.map((rejection, index) => (
                        <li key={`${rejection.row}-${index}`}>{rejection.reason}</li>
                      ))}
                    </ul>
                    {uploadReport.truncated && <p>Only the first 100 row errors are shown.</p>}
                  </details>
                )}
                {dashboard?.real_data && (
                  <div className="next-step">
                    <span><strong>Next: review your records, then train</strong><small>Training runs separately and uses eligible uploaded historical cohorts only.</small></span>
                    <button className="button button-outline" type="button" onClick={() => setActiveView('overview')}>
                      Continue to Train &amp; score
                    </button>
                  </div>
                )}
              </section>
              <div className="records-table-wrap">
                <table className="records-table">
                  <thead>
                    <tr>
                      <th>Student</th>
                      <th>Grade</th>
                      <th>Term</th>
                      <th>Type</th>
                      <th>Attendance</th>
                      <th>Absences</th>
                      <th>Prior avg.</th>
                      <th>CAT avg.</th>
                      <th>Change</th>
                      <th>Missing</th>
                      <th>Failing areas</th>
                      <th>Fee ratio</th>
                      <th>End-term mark</th>
                      <th>Risk</th>
                      <th>Cutoff</th>
                      <th>Feature date</th>
                      <th>Assessment date</th>
                      <th>Recorded</th>
                    </tr>
                  </thead>
                  <tbody>
                    {recordRows.map((record) => (
                      <tr key={record.id}>
                        <td>
                          <strong>{record.first_name} {record.surname}</strong>
                          <small>{record.registration_no}</small>
                        </td>
                        <td>{record.grade} {record.stream}</td>
                        <td>{record.year} · {record.term_label}</td>
                        <td><span className={`record-type ${record.end_term_mean === null ? 'prediction' : ''}`}>{record.record_type}</span></td>
                        <td>{record.attendance_rate_midterm === null ? '—' : percentage(record.attendance_rate_midterm)}</td>
                        <td>{record.consecutive_absences_max}</td>
                        <td>{record.prior_term_mean ?? '—'}</td>
                        <td>{record.current_cat_mean ?? '—'}</td>
                        <td>{record.score_delta === null ? '—' : record.score_delta.toFixed(1)}</td>
                        <td>{record.missing_assignments}</td>
                        <td>{record.failing_learning_areas}</td>
                        <td>{record.fee_balance_ratio === null ? '—' : percentage(record.fee_balance_ratio)}</td>
                        <td>{record.end_term_mean ?? '—'}</td>
                        <td>{record.risk_level ? `${record.risk_level} · ${percentage(record.risk_probability)}` : '—'}</td>
                        <td>{record.cutoff_date}</td>
                        <td>{record.features_recorded_at}</td>
                        <td>{record.assessment_date ?? '—'}</td>
                        <td>{record.recorded_at}</td>
                      </tr>
                    ))}
                    {!recordsLoading && recordRows.length === 0 && (
                      <tr><td className="empty-row" colSpan="18">No uploaded records.</td></tr>
                    )}
                    {recordsLoading && (
                      <tr><td className="empty-row" colSpan="18">Loading…</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
              <div className="records-pagination">
                <button
                  className="button button-outline"
                  onClick={() => setRecordPage((page) => page - 1)}
                  disabled={recordPage <= 1 || recordsLoading}
                >
                  Previous
                </button>
                <span>Page {recordCount ? recordPage : 1} of {Math.max(recordTotalPages, 1)}</span>
                <button
                  className="button button-outline"
                  onClick={() => setRecordPage((page) => page + 1)}
                  disabled={recordPage >= recordTotalPages || recordsLoading}
                >
                  Next
                </button>
              </div>
            </section>
          )}
        </div>
      </main>
    </div>
  );
}
