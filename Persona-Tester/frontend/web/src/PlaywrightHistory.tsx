import { Fragment, useEffect, useState, useCallback } from 'react'
import { ScriptModal } from './ScriptModal'
import { API_BASE } from './config'
import './PlaywrightHistory.css'

interface PlaywrightExecution {
  id: string
  persona_id: string
  website_id: string
  run_id: string | null
  url: string
  generated_script: string
  browser_name: string
  status: string
  execution_log: unknown[]
  langfuse_trace_id?: string
  langfuse_trace_url?: string | null
  error_message: string | null
  screenshot_base64: string | null
  duration_ms: number
  created_at: string
  completed_at: string | null
  persona_name: string | null
  website_domain: string | null
  dom_size: number | null
}

const PASSED_STATUSES = new Set(['success', 'completed'])
const FAILED_STATUSES = new Set(['error', 'failed'])
const NOT_RUN_STATUSES = new Set(['scenario_generated', 'pending'])

function isPassedStatus(status: string): boolean {
  return PASSED_STATUSES.has(status)
}

function isFailedStatus(status: string): boolean {
  return FAILED_STATUSES.has(status)
}

function isNotRunStatus(status: string): boolean {
  return NOT_RUN_STATUSES.has(status)
}

function statusClass(status: string): string {
  if (isPassedStatus(status)) return 'success'
  if (isFailedStatus(status)) return 'error'
  if (status === 'running') return 'running'
  return 'pending'
}

function normalizeExecutionLog(input: unknown): string[] {
  if (!Array.isArray(input)) return []

  return input.map((entry, idx) => {
    if (typeof entry === 'string') return entry

    if (entry && typeof entry === 'object') {
      const item = entry as Record<string, unknown>
      const step = typeof item.step === 'number' ? `Step ${item.step}` : `Step ${idx + 1}`
      const action = typeof item.action === 'string' ? item.action : ''
      const status = typeof item.status === 'string' ? item.status : ''
      const response = typeof item.response === 'string' ? item.response : ''
      const error = typeof item.error === 'string' ? item.error : ''
      const parts = [step, action, status].filter(Boolean)
      const summary = parts.join(' - ')

      if (error) return `${summary} | Error: ${error}`.trim()
      if (response) return `${summary} | ${response}`.trim()
      if (summary) return summary

      try {
        return JSON.stringify(item)
      } catch {
        return String(entry)
      }
    }

    return String(entry)
  })
}

function StatusBadge({ status }: { status: string }) {
  const label = isPassedStatus(status)
    ? 'Passed'
    : isFailedStatus(status)
      ? 'Failed'
      : isNotRunStatus(status)
        ? 'Not run'
        : status

  return (
    <span className={`pw-status-badge pw-status-${statusClass(status)}`}>
      {label}
    </span>
  )
}

function formatDuration(ms: number | null | undefined): string {
  if (!ms || ms <= 0) return 'Not recorded'
  if (ms < 1000) return `${ms}ms`
  return `${(ms / 1000).toFixed(1)}s`
}

function executionDurationMs(execution: PlaywrightExecution): number | null {
  if (Number.isFinite(execution.duration_ms) && execution.duration_ms > 0) {
    return execution.duration_ms
  }
  if (!isNotRunStatus(execution.status) && execution.completed_at && execution.created_at) {
    const startedAt = new Date(execution.created_at).getTime()
    const completedAt = new Date(execution.completed_at).getTime()
    if (Number.isFinite(startedAt) && Number.isFinite(completedAt) && completedAt > startedAt) {
      return completedAt - startedAt
    }
  }
  return null
}

function formatDate(dateStr: string): string {
  try {
    const d = new Date(dateStr)
    return d.toLocaleString(undefined, {
      month: 'short', day: 'numeric',
      hour: '2-digit', minute: '2-digit'
    })
  } catch {
    return dateStr
  }
}

interface PlaywrightHistoryProps {
  onBack?: () => void
}

export function PlaywrightHistory({ onBack }: PlaywrightHistoryProps) {
  const [executions, setExecutions] = useState<PlaywrightExecution[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [selectedExecution, setSelectedExecution] = useState<PlaywrightExecution | null>(null)
  const [modalOpen, setModalOpen] = useState(false)
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [search, setSearch] = useState('')
  const [expandedLog, setExpandedLog] = useState<string | null>(null)

  const fetchExecutions = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const res = await fetch(`${API_BASE}/playwright/executions?limit=100`)
      if (!res.ok) throw new Error(`API error (${res.status})`)
      const data = (await res.json()) as PlaywrightExecution[]
      setExecutions(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load executions')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    fetchExecutions()
  }, [fetchExecutions])

  const filtered = executions.filter(ex => {
    const matchesStatus =
      filterStatus === 'all' ||
      (filterStatus === 'passed' && isPassedStatus(ex.status)) ||
      (filterStatus === 'failed' && isFailedStatus(ex.status))
    const searchLower = search.toLowerCase()
    const matchesSearch = !search ||
      (ex.persona_name?.toLowerCase().includes(searchLower)) ||
      (ex.website_domain?.toLowerCase().includes(searchLower)) ||
      ex.url.toLowerCase().includes(searchLower)
    return matchesStatus && matchesSearch
  })

  const durations = executions
    .map(executionDurationMs)
    .filter((duration): duration is number => duration !== null)

  const passedCount = executions.filter(e => isPassedStatus(e.status)).length
  const failedCount = executions.filter(e => isFailedStatus(e.status)).length
  const executedCount = passedCount + failedCount

  const stats = {
    total: executions.length,
    passed: passedCount,
    failed: failedCount,
    avgDuration: durations.length > 0
      ? Math.round(durations.reduce((s, duration) => s + duration, 0) / durations.length)
      : 0,
    passRate: executedCount > 0 ? Math.round((passedCount / executedCount) * 100) : 0,
  }

  const openModal = (ex: PlaywrightExecution) => {
    setSelectedExecution(ex)
    setModalOpen(true)
  }

  return (
    <div className="pw-history">
      {/* Page Header */}
      <div className="pw-header">
        <div className="pw-header-left">
          {onBack && (
            <button className="pw-back-btn" onClick={onBack}>
              ← Back
            </button>
          )}
          <div>
            <h1 className="pw-title">Playwright Test History</h1>
            <p className="pw-subtitle">Generated scripts, execution logs, and screenshots</p>
          </div>
        </div>
        <button className="pw-refresh-btn" onClick={fetchExecutions} disabled={loading}>
          {loading ? 'Loading…' : 'Refresh'}
        </button>
      </div>

      {/* Stats Row */}
      <div className="pw-stats-row">
        <div className="pw-stat">
          <span className="pw-stat-value">{stats.total}</span>
          <span className="pw-stat-label">Total Runs</span>
        </div>
        <div className="pw-stat pw-stat-success">
          <span className="pw-stat-value">{stats.passed}</span>
          <span className="pw-stat-label">Passed</span>
        </div>
        <div className="pw-stat pw-stat-error">
          <span className="pw-stat-value">{stats.failed}</span>
          <span className="pw-stat-label">Failed</span>
        </div>
        <div className="pw-stat">
          <span className="pw-stat-value">
            {stats.passRate}%
          </span>
          <span className="pw-stat-label">Pass Rate</span>
        </div>
        <div className="pw-stat">
          <span className="pw-stat-value">{formatDuration(stats.avgDuration)}</span>
          <span className="pw-stat-label">Avg Duration</span>
        </div>
      </div>

      {/* Filters */}
      <div className="pw-filters">
        <input
          className="pw-search"
          type="text"
          placeholder="Search by persona, domain, URL…"
          value={search}
          onChange={e => setSearch(e.target.value)}
        />
        <div className="pw-filter-tabs">
          {(['all', 'passed', 'failed'] as const).map(s => (
            <button
              key={s}
              className={`pw-filter-tab ${filterStatus === s ? 'active' : ''}`}
              onClick={() => setFilterStatus(s)}
            >
              {s === 'all' ? 'All' : s === 'passed' ? 'Passed' : 'Failed'}
              <span className="pw-tab-count">
                {s === 'all' ? executions.length
                  : s === 'passed'
                    ? stats.passed
                    : stats.failed}
              </span>
            </button>
          ))}
        </div>
      </div>

      {/* Error */}
      {error && <div className="pw-error">{error}</div>}

      {/* Table */}
      {loading ? (
        <div className="pw-loading">Loading executions…</div>
      ) : filtered.length === 0 ? (
        <div className="pw-empty">
          {executions.length === 0
            ? 'No playwright test executions yet. Click "Run Script" on a persona to generate one.'
            : 'No executions match your filters.'}
        </div>
      ) : (
        <div className="pw-table-wrap">
          <table className="pw-table">
            <thead>
              <tr>
                <th>Status</th>
                <th>Persona</th>
                <th>Website</th>
                <th>Browser</th>
                <th>Duration</th>
                <th>Date</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map(ex => (
                <Fragment key={ex.id}>
                  <tr key={ex.id} className={`pw-row pw-row-${statusClass(ex.status)}`}>
                    <td><StatusBadge status={ex.status} /></td>
                    <td className="pw-cell-persona">
                      <span className="pw-persona-name">{ex.persona_name ?? '—'}</span>
                    </td>
                    <td className="pw-cell-domain">
                      <span className="pw-domain">{ex.website_domain ?? '—'}</span>
                      <span className="pw-url" title={ex.url}>
                        {ex.url.length > 45 ? ex.url.slice(0, 45) + '…' : ex.url}
                      </span>
                    </td>
                    <td>
                      <span className="pw-browser-badge">{ex.browser_name}</span>
                    </td>
                    <td className="pw-cell-duration">
                      {isNotRunStatus(ex.status) ? 'Not run' : formatDuration(executionDurationMs(ex))}
                    </td>
                    <td className="pw-cell-date">{formatDate(ex.created_at)}</td>
                    <td className="pw-cell-actions">
                      <button
                        className="pw-action-btn pw-btn-script"
                        onClick={() => openModal(ex)}
                        title="View script and logs"
                      >
                        View Script
                      </button>
                      <button
                        className={`pw-action-btn pw-btn-log ${expandedLog === ex.id ? 'active' : ''}`}
                        onClick={() => setExpandedLog(expandedLog === ex.id ? null : ex.id)}
                        title="Toggle quick log"
                      >
                        {expandedLog === ex.id ? 'Hide Log' : 'Quick Log'}
                      </button>
                    </td>
                  </tr>
                  {expandedLog === ex.id && (
                    <tr key={`${ex.id}-log`} className="pw-log-row">
                      <td colSpan={7}>
                        <div className="pw-inline-log">
                          {ex.execution_log.length === 0 ? (
                            <span className="pw-log-empty">No log entries</span>
                          ) : (
                            normalizeExecutionLog(ex.execution_log).map((line, i) => (
                              <div key={i} className={`pw-log-line ${line.toLowerCase().startsWith('error') ? 'pw-log-error' : ''}`}>
                                <span className="pw-log-num">{i + 1}</span>
                                {line}
                              </div>
                            ))
                          )}
                          {ex.error_message && (
                            <div className="pw-log-line pw-log-error">
                              <span className="pw-log-num">!</span>
                              {ex.error_message}
                            </div>
                          )}
                        </div>
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Script Modal */}
      {modalOpen && selectedExecution && (
        <ScriptModal
          executionId={selectedExecution.id}
          script={selectedExecution.generated_script}
          logs={selectedExecution.execution_log}
          status={selectedExecution.status}
          url={selectedExecution.url}
          personaName={selectedExecution.persona_name ?? 'Unknown'}
          browserName={selectedExecution.browser_name}
          durationMs={selectedExecution.duration_ms}
          errorMessage={selectedExecution.error_message}
          screenshotBase64={selectedExecution.screenshot_base64}
          langfuseTraceUrl={selectedExecution.langfuse_trace_url}
          onClose={() => setModalOpen(false)}
          onScriptUpdated={(newScript) => {
            setSelectedExecution((prev) => (prev ? { ...prev, generated_script: newScript } : prev))
            setExecutions((prev) =>
              prev.map((ex) => (ex.id === selectedExecution.id ? { ...ex, generated_script: newScript } : ex))
            )
          }}
          onRunResult={(result) => {
            setSelectedExecution((prev) =>
              prev
                ? {
                    ...prev,
                    generated_script: result.generated_script,
                    status: result.status,
                    execution_log: normalizeExecutionLog(result.execution_log || result.steps_detail || []),
                    langfuse_trace_id: result.langfuse_trace_id,
                    langfuse_trace_url: result.langfuse_trace_url,
                    error_message: result.error_message,
                    duration_ms: result.duration_ms,
                    screenshot_base64: result.screenshot_base64,
                  }
                : prev
            )
            fetchExecutions()
          }}
        />
      )}
    </div>
  )
}
