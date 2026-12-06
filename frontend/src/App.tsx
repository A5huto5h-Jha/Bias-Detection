import { useEffect, useState, type FormEvent, type ReactNode } from 'react'
import Coverage from './Coverage'
import {
  createInvestigation,
  fetchHealth,
  getInvestigation,
  listInvestigations,
  type CanonicalEvidence,
  type HealthResponse,
  type InvestigationResponse,
  type InvestigationStatus,
} from './services/api'

const paths: Record<string, string> = {
  grid: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  compare: 'M3 5h18v14H3zM12 5v14',
  shield: 'M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11zM9 12l2 2 4-4',
  paper: 'M4 4h15v16H4zM8 8h7M8 12h7M8 16h5',
  clock: 'M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20zM12 6v6l4 2',
  lab: 'M9 3h6m-5 0v7l-6 9v2h16v-2l-6-9V3M7 16h10',
  link: 'M10 13a4 4 0 0 0 6 0l4-4a4 4 0 0 0-6-6l-2 2m2 6a4 4 0 0 0-6 0l-4 4a4 4 0 0 0 6 6l2-2',
  upload: 'M12 16V3m-5 5 5-5 5 5M4 16v5h16v-5',
  plus: 'M12 5v14M5 12h14',
  arrow: 'M4 12h15m-6-6 6 6-6 6',
  check: 'm5 12 4 4L19 6',
  search: 'M10 17a7 7 0 1 0 0-14 7 7 0 0 0 0 14zm5-2 6 6',
  logo: 'm12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10M7 5l10 5',
}

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      className="shrink-0"
    >
      <path d={paths[name]} />
    </svg>
  )
}

const nav = [
  ['workspace', 'grid', 'Investigation workspace'],
  ['comparison', 'compare', 'Cross-source comparison'],
  ['assessment', 'shield', 'Bias assessment'],
  ['publishers', 'paper', 'Publisher intelligence'],
  ['timeline', 'clock', 'Event timeline'],
  ['laboratory', 'lab', 'Research laboratory'],
]

const sources = [
  ['CL', 'City Ledger', 'Council approves downtown transit expansion', 'Civic funding', '“The council approved the first phase in a 7–2 vote.”'],
  ['MR', 'Metro Review', 'Transit vote draws questions over project costs', 'Budget scrutiny', '“The first phase is estimated to cost $240 million.”'],
  ['PW', 'Public Wire', 'What the new transit plan means for commuters', 'Rider access', '“The first phase adds two stations to the corridor.”'],
]

interface CaseItem {
  id: string
  title: string
  type: string
  stamp: number
  isDemo?: boolean
  backend?: InvestigationResponse
}

const samples: CaseItem[] = [
  { id: 'INV-024', title: 'Downtown transit expansion', type: 'Demo case', stamp: Date.now(), isDemo: true },
  { id: 'INV-023', title: 'Regional housing policy', type: 'Demo case', stamp: Date.now() - 86400000, isDemo: true },
  { id: 'INV-022', title: 'Coastal resilience funding', type: 'Demo case', stamp: Date.now() - 172800000, isDemo: true },
]

const card = 'rounded-xl border border-canvas/20 bg-panel'
const button = 'inline-flex min-h-11 items-center justify-center gap-2 rounded-lg px-4 text-sm font-semibold disabled:opacity-50'
const mono = 'font-mono text-xs tracking-wide'

function Panel({ title, meta, children }: { title: string; meta?: string; children: ReactNode }) {
  return (
    <section className={card}>
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-canvas/20 px-5 py-4">
        <h2 className="font-semibold">{title}</h2>
        {meta && <span className={`${mono} text-slate-600`}>{meta}</span>}
      </header>
      {children}
    </section>
  )
}

function route() {
  return location.hash.slice(2).split('?')[0] || 'workspace'
}

function investigationToCase(inv: InvestigationResponse): CaseItem {
  const firstEvidence = inv.evidence[0]
  const extractedTitle = firstEvidence?.location_within_source?.title
  const fallbackTitle =
    inv.submitted_url ||
    (inv.submitted_text ? inv.submitted_text.trim().slice(0, 75) : `Investigation ${inv.id.slice(0, 8)}`)

  return {
    id: inv.id,
    title: extractedTitle || fallbackTitle,
    type: `Live ${inv.input_type.toUpperCase()} · ${inv.status}`,
    stamp: new Date(inv.created_at).getTime(),
    backend: inv,
  }
}

function statusTone(status: InvestigationStatus) {
  switch (status) {
    case 'done':
      return 'border-emerald-400/40 bg-emerald-950/60 text-emerald-200'
    case 'failed':
      return 'border-rose-400/40 bg-rose-950/60 text-rose-200'
    case 'running':
      return 'border-sky-400/40 bg-graphite text-evidence'
    default:
      return 'border-amber-200/40 bg-graphite text-insight'
  }
}

function formatStamp(value?: string | null) {
  if (!value) return 'Not available'
  const dt = new Date(value)
  if (Number.isNaN(dt.getTime())) return value
  return dt.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

function extractionBadgeTone(status: string) {
  switch (status.toLowerCase()) {
    case 'static':
      return 'border-emerald-400/40 bg-emerald-950/60 text-emerald-200'
    case 'rendered':
      return 'border-sky-400/50 bg-sky-950/60 text-sky-200'
    case 'partial':
      return 'border-insight/60 bg-graphite text-insight'
    case 'failed':
    default:
      return 'border-rose-400/50 bg-rose-950/60 text-rose-200'
  }
}

function extractionPathLabel(path: string) {
  switch (path.toLowerCase()) {
    case 'static':
      return 'static (HTTPX)'
    case 'rendered':
      return 'rendered (Playwright)'
    case 'direct_text':
      return 'direct_text'
    default:
      return path
  }
}

function EvidenceCard({ item, index }: { item: CanonicalEvidence; index: number }) {
  const [expanded, setExpanded] = useState(false)
  const loc = item.location_within_source || {}
  const status = String(loc.extraction_status || 'static').toLowerCase()
  const path = String(loc.extraction_path || 'static').toLowerCase()
  const isPartial = status === 'partial'
  const previewLimit = 520
  const needsTruncation = item.text.length > previewLimit
  const displayedText =
    expanded || !needsTruncation ? item.text : `${item.text.slice(0, previewLimit).trimEnd()}…`

  return (
    <article className="space-y-4 p-5 text-sm">
      {isPartial && (
        <div className="rounded-lg border border-insight/40 bg-graphite px-4 py-3 text-insight">
          <strong>Partial extraction:</strong> Paywall indicators or short text detected. Only publicly visible preview text was retained without bypassing.
        </div>
      )}

      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 space-y-1">
          <div className={`${mono} text-evidence`}>ARTICLE PREVIEW #{index + 1} · {item.modality.toUpperCase()}</div>
          <h3 className="text-lg font-semibold text-canvas">{loc.title || 'Untitled article'}</h3>
          <a
            href={item.source_reference}
            target="_blank"
            rel="noreferrer"
            className="block truncate font-mono text-xs text-evidence hover:underline"
          >
            {item.source_reference}
          </a>
        </div>
        <div className="flex flex-wrap gap-2">
          <span className={`${mono} rounded border border-canvas/20 bg-graphite px-2.5 py-1 text-canvas`}>
            PATH: {extractionPathLabel(path)}
          </span>
          <span className={`${mono} rounded border px-2.5 py-1 ${extractionBadgeTone(status)}`}>
            STATUS: {status.toUpperCase()}
          </span>
        </div>
      </div>

      <dl className="grid gap-3 rounded-lg border border-canvas/15 bg-graphite p-4 sm:grid-cols-2 lg:grid-cols-5">
        <div>
          <dt className={`${mono} text-slate-300/70`}>PUBLISHER</dt>
          <dd className="mt-1 font-medium text-canvas">{loc.publisher || 'Not specified'}</dd>
        </div>
        <div>
          <dt className={`${mono} text-slate-300/70`}>AUTHOR</dt>
          <dd className="mt-1 font-medium text-canvas">{loc.author || 'Not specified'}</dd>
        </div>
        <div>
          <dt className={`${mono} text-slate-300/70`}>PUBLISHED (UTC/LOCAL)</dt>
          <dd className="mt-1 font-medium text-canvas">{formatStamp(item.published_at)}</dd>
        </div>
        <div>
          <dt className={`${mono} text-slate-300/70`}>EXTRACTION PATH</dt>
          <dd className="mt-1 font-medium text-evidence">{extractionPathLabel(path)}</dd>
        </div>
        <div>
          <dt className={`${mono} text-slate-300/70`}>CONFIDENCE · LENGTH</dt>
          <dd className="mt-1 font-medium text-canvas">
            {(item.extraction_confidence * 100).toFixed(0)}% · {item.text.length.toLocaleString()} chars
          </dd>
        </div>
      </dl>

      <div className="rounded-lg border border-canvas/15 bg-graphite p-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 border-b border-canvas/15 pb-2">
          <span className={`${mono} text-evidence`}>
            {expanded || !needsTruncation ? 'EXTRACTED ARTICLE TEXT' : 'ARTICLE PREVIEW'}
          </span>
          <div className="flex items-center gap-3">
            <span className={`${mono} text-slate-300/70`}>SHA-256: {item.content_hash.slice(0, 16)}…</span>
            {needsTruncation && (
              <button
                type="button"
                onClick={() => setExpanded((prev) => !prev)}
                className="font-mono text-xs text-evidence hover:underline"
              >
                {expanded ? 'Show preview' : 'Show full text'}
              </button>
            )}
          </div>
        </div>
        <div className="max-h-96 overflow-y-auto whitespace-pre-line leading-6 text-canvas/95">
          {displayedText}
        </div>
      </div>

      <details className="rounded-lg border border-canvas/15 bg-graphite px-4 py-2">
        <summary className={`${mono} cursor-pointer py-1 text-evidence`}>Inspect CanonicalEvidence JSON</summary>
        <pre className="mt-2 max-h-64 overflow-auto text-xs leading-5 text-canvas/85">
          {JSON.stringify(item, null, 2)}
        </pre>
      </details>
    </article>
  )
}

export default function App() {
  const [page, setPage] = useState(route)
  const [cases, setCases] = useState<CaseItem[]>(samples)
  const [selected, setSelected] = useState(samples[0].id)
  const [url, setUrl] = useState('')
  const [text, setText] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [filter, setFilter] = useState('')
  const [claim, setClaim] = useState('All findings')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [apiError, setApiError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  useEffect(() => {
    const change = () => setPage(route())
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])

  useEffect(() => {
    let active = true
    async function bootstrap() {
      try {
        const [h, existing] = await Promise.all([fetchHealth(), listInvestigations()])
        if (!active) return
        setHealth(h)
        if (existing.length > 0) {
          const liveCases = existing.map(investigationToCase)
          setCases([...liveCases, ...samples])
        }
      } catch {
        if (active) setHealth(null)
      }
    }
    void bootstrap()
    return () => {
      active = false
    }
  }, [])

  const current = cases.find((c) => c.id === selected) ?? cases[0]
  const activeBackend = current.backend
  const activeStatus = activeBackend?.status

  useEffect(() => {
    if (!activeBackend || (activeStatus !== 'queued' && activeStatus !== 'running')) return

    let cancelled = false
    const timer = window.setInterval(async () => {
      try {
        const updated = await getInvestigation(activeBackend.id)
        if (cancelled) return
        const mapped = investigationToCase(updated)
        setCases((prev) => prev.map((c) => (c.id === updated.id ? mapped : c)))
      } catch {
        // Keep polling transiently in case server is restarting
      }
    }, 600)

    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [activeBackend?.id, activeStatus])

  const demo = current.id === samples[0].id
  const intake = ['url', 'upload', 'text'].includes(page)
  const mode = intake ? page : 'url'
  const heading =
    nav.find((n) => n[0] === page)?.[2] ??
    (page === 'upload' ? 'Upload evidence' : page === 'text' ? 'Paste article text' : 'Submit a URL')

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    setApiError(null)

    if (mode === 'upload') {
      const title = file?.name
      if (!title) return
      const item: CaseItem = {
        id: `INV-${String(cases.length + 22).padStart(3, '0')}`,
        title,
        type: 'Session draft',
        stamp: Date.now(),
      }
      setCases((prev) => [item, ...prev])
      setSelected(item.id)
      setFile(null)
      location.hash = '/workspace'
      return
    }

    const payload =
      mode === 'text'
        ? { input_type: 'text' as const, submitted_text: text.trim() }
        : { input_type: 'url' as const, submitted_url: url.trim() }

    if (mode === 'text' && !payload.submitted_text) return
    if (mode === 'url' && !payload.submitted_url) return

    setSubmitting(true)
    try {
      const created = await createInvestigation(payload)
      const mapped = investigationToCase(created)
      setCases((prev) => [mapped, ...prev.filter((c) => c.id !== created.id)])
      setSelected(created.id)
      setUrl('')
      setText('')
      location.hash = '/workspace'

      // Refresh once quickly in case BackgroundTasks completed rapidly
      const latest = await getInvestigation(created.id)
      setCases((prev) => prev.map((c) => (c.id === latest.id ? investigationToCase(latest) : c)))
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Failed to submit investigation to backend.')
    } finally {
      setSubmitting(false)
    }
  }

  function pick(id: string) {
    setSelected(id)
    location.hash = '/workspace'
  }

  const pipelineSteps = activeBackend
    ? [
        ['Source intake', activeBackend.progress >= 10, 'Submitted'],
        [
          'Safe URL fetch & robots.txt',
          activeBackend.status === 'done' || activeBackend.progress >= 45,
          activeBackend.status === 'failed'
            ? 'Blocked / Error'
            : activeBackend.status === 'done'
              ? 'Verified'
              : activeBackend.progress >= 45
                ? 'Fetching'
                : 'Queued',
        ],
        [
          'Article & metadata extraction',
          activeBackend.status === 'done',
          activeBackend.status === 'done'
            ? `${activeBackend.evidence.length} item`
            : activeBackend.status === 'failed'
              ? 'Halted'
              : activeBackend.status === 'running'
                ? 'Running'
                : 'Pending',
        ],
        [
          'CanonicalEvidence ready',
          activeBackend.status === 'done' && activeBackend.evidence.length > 0,
          activeBackend.status === 'done' ? 'Ready' : 'Waiting',
        ],
      ]
    : ['Source intake', 'Publication retrieval', 'Claim extraction', 'Evidence comparison'].map((step, i) => [
        step,
        demo || i === 0,
        demo ? 'Sample' : i === 0 ? 'Draft' : 'Not run',
      ])

  return (
    <div className="min-h-screen bg-graphite text-canvas lg:grid lg:grid-cols-[246px_minmax(0,1fr)]">
      <aside className="flex flex-col bg-[#111827] px-4 pb-4 text-slate-300 lg:sticky lg:top-0 lg:h-screen lg:overflow-y-auto">
        <a href="#/workspace" className="flex items-center gap-3 border-b border-canvas/20 px-2 py-6">
          <span className="grid size-10 place-items-center rounded-lg border border-sky-400/40 bg-[#1E293B] text-[#38BDF8]">
            <Icon name="logo" size={23} />
          </span>
          <span>
            <strong className="block text-base tracking-[.19em] text-white">VERITAS</strong>
            <span className={`${mono} text-slate-300`}>MEDIA INTELLIGENCE</span>
          </span>
        </a>
        <div className={`${mono} mb-2 mt-6 px-2 text-slate-300`}>WORKSPACE</div>
        <nav aria-label="Workspace" className="grid grid-cols-1 gap-1 sm:grid-cols-2 lg:grid-cols-1">
          {nav.map(([id, icon, label]) => (
            <a
              key={id}
              href={`#/${id}`}
              aria-current={page === id ? 'page' : undefined}
              className={`flex min-h-11 items-center gap-2.5 rounded-md px-2.5 text-sm ${
                page === id ? 'bg-[#1E293B] text-[#38BDF8] ring-1 ring-inset ring-canvas/20' : 'hover:bg-slate-800'
              }`}
            >
              <Icon name={icon} />
              {label}
            </a>
          ))}
        </nav>
        <div className="mt-6 hidden border-t border-canvas/20 pt-5 lg:block">
          <div className={`${mono} mb-2 px-2`}>RECENT CASES</div>
          {cases.slice(0, 5).map((c) => (
            <button
              key={c.id}
              onClick={() => pick(c.id)}
              className={`flex min-h-11 w-full items-center gap-2 truncate rounded-md px-2 text-left text-sm hover:bg-slate-800 ${
                c.id === selected ? 'text-white' : ''
              }`}
            >
              <span
                className={`size-1.5 shrink-0 rounded-full ${
                  c.id === selected ? 'bg-[#38BDF8]' : 'bg-slate-500'
                }`}
              />
              <span className="truncate">{c.title}</span>
            </button>
          ))}
        </div>
        <div className="mt-auto hidden items-center gap-3 border-t border-canvas/20 pt-4 lg:flex">
          <span className="grid size-9 place-items-center rounded-full bg-[#1E293B] text-sm text-white">R</span>
          <div className="text-sm text-white">
            Research desk
            <div className="text-sm text-slate-300">Local workspace</div>
          </div>
        </div>
      </aside>

      <div className="min-w-0">
        <header className="flex min-h-16 flex-wrap items-center justify-between gap-2 border-b border-canvas/20 bg-panel px-5 sm:px-8">
          <div className="text-sm text-slate-600">
            Workspace <span className="mx-2 text-slate-500">/</span> <strong className="text-slate-900">{heading}</strong>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <span
              className={`${mono} inline-flex items-center gap-2 rounded-full border px-3 py-1 ${
                health
                  ? 'border-emerald-400/40 bg-graphite text-emerald-200'
                  : 'border-rose-400/40 bg-graphite text-rose-200'
              }`}
            >
              <span className={`size-2 rounded-full ${health ? 'bg-emerald-400' : 'bg-rose-400'}`} />
              {health ? `API ONLINE · ${health.app_name} ${health.version}` : 'API OFFLINE'}
            </span>
            <a href="#/url" className={`${button} bg-evidence text-graphite hover:underline`}>
              <Icon name="plus" size={16} />
              New investigation
            </a>
          </div>
        </header>

        <main className="mx-auto max-w-[1550px] px-5 py-8 sm:px-8">
          <div className={`${mono} mb-3 flex items-center gap-2 font-semibold text-evidence`}>
            <span className="size-2 rounded-sm bg-[#38BDF8]" />
            {page === 'workspace' ? 'INVESTIGATION DESK' : intake ? 'EVIDENCE INTAKE' : current.id}
          </div>
          <h1 className="text-3xl font-bold tracking-tight sm:text-[36px]">{heading}</h1>
          <p className="mt-2 mb-7 text-sm leading-6 text-slate-600">
            {page === 'workspace'
              ? 'Submit a live article URL or text to run the safe fetcher & extractor, or inspect the demo case.'
              : intake
                ? 'Submit a URL or article text to fetch, validate, and extract metadata live via FastAPI.'
                : current.title}
          </p>

          {(page === 'workspace' || intake) && (
            <div className={`grid gap-5 ${!intake ? 'xl:grid-cols-[minmax(0,1fr)_320px]' : ''}`}>
              <div className="min-w-0 space-y-5">
                {!intake && demo && <Coverage />}

                {!intake && activeBackend && (
                  <Panel
                    title="Live fetcher & extraction output"
                    meta={`${activeBackend.status.toUpperCase()} · ${activeBackend.progress}%`}
                  >
                    {activeBackend.status === 'failed' && (
                      <div className="space-y-3 p-5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className={`${mono} text-rose-300`}>ARTICLE PREVIEW · EXTRACTION FAILED</span>
                          <div className="flex flex-wrap gap-2">
                            <span className={`${mono} rounded border border-canvas/20 bg-graphite px-2.5 py-1 text-canvas`}>
                              PATH: none
                            </span>
                            <span className={`${mono} rounded border px-2.5 py-1 ${extractionBadgeTone('failed')}`}>
                              STATUS: FAILED
                            </span>
                          </div>
                        </div>
                        <div className="rounded-lg border border-rose-400/40 bg-rose-950/50 p-4 text-sm text-rose-200">
                          <p>{activeBackend.error_message || 'Unable to fetch or extract this source.'}</p>
                          {activeBackend.submitted_url && (
                            <p className="mt-2 font-mono text-xs text-rose-200/80">
                              Target: {activeBackend.submitted_url}
                            </p>
                          )}
                        </div>
                      </div>
                    )}

                    {(activeBackend.status === 'queued' || activeBackend.status === 'running') && (
                      <div className="space-y-3 p-5 text-sm">
                        <div className="flex items-center justify-between">
                          <span>Validating URL, checking robots.txt, and extracting article text…</span>
                          <span className={mono}>{activeBackend.progress}%</span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded bg-graphite">
                          <div
                            className="h-full bg-evidence transition-all duration-300"
                            style={{ width: `${Math.max(activeBackend.progress, 12)}%` }}
                          />
                        </div>
                      </div>
                    )}

                    {activeBackend.evidence.length > 0 && (
                      <div className="divide-y divide-canvas/20">
                        {activeBackend.evidence.map((ev, idx) => (
                          <EvidenceCard key={ev.content_hash + idx} item={ev} index={idx} />
                        ))}
                      </div>
                    )}
                  </Panel>
                )}

                <section className={`${card} overflow-hidden`}>
                  <div className="relative overflow-hidden bg-[#1E293B] px-6 py-5 text-white">
                    <svg
                      aria-hidden="true"
                      className="pointer-events-none absolute right-0 top-0 h-full w-52 text-[#38BDF8] opacity-35"
                      viewBox="0 0 210 100"
                      fill="none"
                    >
                      <path
                        d="M35 105 83 57 123 68 150 22 209 45M83 57l62 43M123 68l87 26m-60-72 56-15"
                        stroke="currentColor"
                      />
                      {[
                        [83, 57],
                        [123, 68],
                        [150, 22],
                        [209, 45],
                        [145, 100],
                        [206, 7],
                      ].map(([x, y]) => (
                        <circle key={x} cx={x} cy={y} r="4" fill="currentColor" />
                      ))}
                    </svg>
                    <div className={`${mono} relative mb-1 text-sky-300`}>SOURCE INTAKE</div>
                    <h2 className="relative text-xl font-semibold">Start an investigation</h2>
                    <p className="relative mt-1 text-sm text-slate-200">
                      URL and Text modes run live against the backend ingestion pipeline.
                    </p>
                  </div>
                  <form onSubmit={submit} className="p-5 sm:p-6">
                    <nav aria-label="Submission method" className="mb-5 flex flex-wrap gap-1 border-b border-canvas/20">
                      {[
                        ['url', 'link', 'Article URL'],
                        ['text', 'paper', 'Paste text'],
                        ['upload', 'upload', 'Upload media'],
                      ].map(([id, icon, label]) => (
                        <a
                          key={id}
                          href={`#/${id}`}
                          aria-current={mode === id ? 'page' : undefined}
                          className={`${button} rounded-none border-b-2 px-2 sm:px-3 ${
                            mode === id
                              ? 'border-evidence text-evidence'
                              : 'border-transparent text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          <Icon name={icon} size={16} />
                          {label}
                        </a>
                      ))}
                    </nav>

                    <label htmlFor="evidence" className="mb-2 block text-sm font-semibold">
                      {mode === 'url' ? 'Article URL' : mode === 'text' ? 'Article text' : 'Evidence file'}
                    </label>

                    {mode === 'text' ? (
                      <textarea
                        id="evidence"
                        required
                        rows={5}
                        value={text}
                        onChange={(e) => setText(e.target.value)}
                        placeholder="Paste the article text here"
                        className="w-full rounded-lg border border-canvas/40 bg-graphite p-3 text-sm text-canvas"
                      />
                    ) : mode === 'upload' ? (
                      <input
                        id="evidence"
                        required
                        type="file"
                        onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                        accept="image/*,audio/*,video/*,.pdf,.txt"
                        className="block min-h-11 w-full rounded-lg border border-dashed border-slate-400 p-3 text-sm file:mr-3 file:font-semibold"
                      />
                    ) : (
                      <div className="space-y-2">
                        <input
                          id="evidence"
                          required
                          type="text"
                          value={url}
                          onChange={(e) => setUrl(e.target.value)}
                          placeholder="https://www.bbc.com/news/... or test SSRF e.g. http://127.0.0.1:8000/health"
                          className="min-h-11 w-full rounded-lg border border-canvas/40 bg-graphite px-3 text-sm text-canvas"
                        />
                        <div className="flex flex-wrap items-center gap-2 text-xs">
                          <span className={`${mono} text-slate-300/70`}>QUICK TESTS:</span>
                          {[
                            ['Wikipedia article', 'https://en.wikipedia.org/wiki/Media_bias'],
                            ['Example.org', 'https://example.org/'],
                            ['SSRF block test', 'http://127.0.0.1:8000/health'],
                          ].map(([label, sampleUrl]) => (
                            <button
                              key={sampleUrl}
                              type="button"
                              onClick={() => setUrl(sampleUrl)}
                              className="rounded border border-canvas/20 bg-graphite px-2.5 py-1 text-evidence hover:border-evidence"
                            >
                              {label}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {apiError && (
                      <p className="mt-3 rounded-lg border border-rose-400/40 bg-rose-950/50 px-3 py-2 text-sm text-rose-200">
                        {apiError}
                      </p>
                    )}

                    <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
                      <p className="text-sm text-slate-600">
                        {mode === 'upload'
                          ? 'Media upload stays a local session draft (backend upload lands in Day 3+).'
                          : 'Runs SSRF guard, robots.txt check, Trafilatura extraction, and metadata parsing.'}
                      </p>
                      <button
                        disabled={submitting}
                        className={`${button} bg-evidence text-graphite hover:underline`}
                      >
                        {submitting
                          ? 'Submitting…'
                          : mode === 'upload'
                            ? 'Create draft'
                            : 'Fetch & extract'}
                        <Icon name="arrow" size={16} />
                      </button>
                    </div>
                  </form>
                </section>

                {!intake && (
                  <Panel title="Recent investigations" meta={`${cases.length} CASES`}>
                    <div className="px-5 pt-3">
                      <div className="flex items-center gap-2 text-slate-600">
                        <Icon name="search" size={16} />
                        <input
                          aria-label="Filter investigations"
                          placeholder="Filter investigations…"
                          value={filter}
                          onChange={(e) => setFilter(e.target.value)}
                          className="min-h-11 w-full bg-transparent text-sm"
                        />
                      </div>
                    </div>
                    <div className="divide-y divide-canvas/20">
                      {cases
                        .filter((c) => `${c.title} ${c.id}`.toLowerCase().includes(filter.toLowerCase()))
                        .map((c) => (
                          <button
                            key={c.id}
                            onClick={() => pick(c.id)}
                            aria-pressed={c.id === selected}
                            className="flex min-h-[68px] w-full items-center gap-3 px-5 py-2 text-left hover:bg-slate-50 aria-pressed:bg-sky-50"
                          >
                            <span className="grid size-9 shrink-0 place-items-center rounded-md border border-canvas/20 bg-panel text-slate-600">
                              <Icon name="paper" />
                            </span>
                            <span className="min-w-0 flex-1">
                              <strong className="block truncate text-sm">{c.title}</strong>
                              <span className={`${mono} text-slate-600`}>
                                {c.id.slice(0, 12)} ·{' '}
                                {new Date(c.stamp).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}
                              </span>
                            </span>
                            <span className="text-sm text-slate-700">{c.type}</span>
                            <Icon name="arrow" size={15} />
                          </button>
                        ))}
                      {!cases.some((c) => `${c.title} ${c.id}`.toLowerCase().includes(filter.toLowerCase())) && (
                        <p className="p-5 text-sm">No matching investigations.</p>
                      )}
                    </div>
                  </Panel>
                )}
              </div>

              {!intake && (
                <div className="min-w-0 space-y-5">
                  <Panel title="Case overview" meta={current.id.slice(0, 12)}>
                    <div className="p-5">
                      {activeBackend ? (
                        <span className={`${mono} inline-block rounded border px-2 py-1 ${statusTone(activeBackend.status)}`}>
                          {activeBackend.status.toUpperCase()} · {activeBackend.progress}%
                        </span>
                      ) : (
                        <span className="rounded bg-insight px-2 py-1 text-xs font-semibold text-graphite">
                          {current.type}
                        </span>
                      )}
                      <h3 className="mt-3 break-words text-lg font-semibold">{current.title}</h3>
                      <div className="mt-4 grid grid-cols-2 gap-3">
                        {[
                          [activeBackend ? activeBackend.evidence.length : demo ? 3 : 0, 'Evidence'],
                          [
                            activeBackend
                              ? activeBackend.evidence.reduce((acc, ev) => acc + ev.text.length, 0)
                              : demo
                                ? 3
                                : 0,
                            activeBackend ? 'Chars' : 'Claims',
                          ],
                        ].map(([n, label]) => (
                          <div key={String(label)} className="rounded-lg bg-slate-100 p-3">
                            <strong className="block text-xl">{Number(n).toLocaleString()}</strong>
                            <span className="text-sm text-slate-600">{label}</span>
                          </div>
                        ))}
                      </div>
                      <a href="#/comparison" className={`${button} mt-3 w-full border border-canvas/20 text-evidence`}>
                        Open comparison <Icon name="arrow" size={15} />
                      </a>
                    </div>
                  </Panel>

                  <Panel title="Processing pipeline">
                    <ol className="space-y-4 p-5">
                      {pipelineSteps.map(([step, done, label], i) => (
                        <li key={String(step)} className="flex items-center gap-3 text-sm">
                          <span
                            className={`grid size-6 shrink-0 place-items-center rounded-full ${
                              done ? 'bg-sky-100 text-sky-900' : 'bg-slate-100 text-slate-600'
                            }`}
                          >
                            {done ? <Icon name="check" size={13} /> : i + 1}
                          </span>
                          {step}
                          <span className="ml-auto text-xs text-slate-600">{label}</span>
                        </li>
                      ))}
                    </ol>
                  </Panel>

                  <Panel
                    title="Retrieved publications"
                    meta={
                      activeBackend
                        ? `${String(activeBackend.evidence.length).padStart(2, '0')} SOURCES`
                        : demo
                          ? '03 SOURCES'
                          : '00 SOURCES'
                    }
                  >
                    <div className="divide-y divide-canvas/20">
                      {activeBackend ? (
                        activeBackend.evidence.length > 0 ? (
                          activeBackend.evidence.map((ev, idx) => (
                            <a
                              key={ev.content_hash + idx}
                              href={ev.source_reference}
                              target="_blank"
                              rel="noreferrer"
                              className="flex min-h-11 items-center gap-3 px-5 py-2 text-sm hover:bg-slate-50"
                            >
                              <span
                                className={`${mono} rounded border px-2 py-0.5 ${extractionBadgeTone(
                                  String(ev.location_within_source?.extraction_status || 'static'),
                                )}`}
                              >
                                {String(ev.location_within_source?.extraction_status || 'static').toUpperCase()}
                              </span>
                              <span className="truncate">
                                {ev.location_within_source?.publisher || ev.location_within_source?.title || ev.source_reference}
                              </span>
                            </a>
                          ))
                        ) : (
                          <p className="p-5 text-sm text-slate-600">
                            {activeBackend.status === 'failed'
                              ? 'Extraction failed before producing evidence.'
                              : 'Waiting for extraction to finish…'}
                          </p>
                        )
                      ) : demo ? (
                        sources.map(([code, name]) => (
                          <a
                            key={code}
                            href={`#/comparison#${code}`}
                            onClick={(e) => {
                              e.preventDefault()
                              location.hash = '/comparison'
                            }}
                            className="flex min-h-11 items-center gap-3 px-5 py-2 text-sm hover:bg-slate-50"
                          >
                            <span className={`${mono} rounded bg-slate-100 p-1.5`}>{code}</span>
                            {name}
                          </a>
                        ))
                      ) : (
                        <p className="p-5 text-sm text-slate-600">No publications available for this case.</p>
                      )}
                    </div>
                  </Panel>
                </div>
              )}
            </div>
          )}

          {!intake &&
            page !== 'workspace' &&
            (!demo ? (
              <div className="space-y-5">
                {activeBackend && activeBackend.evidence.length > 0 && (
                  <Panel title="Extracted source evidence" meta={activeBackend.status.toUpperCase()}>
                    <div className="divide-y divide-canvas/20">
                      {activeBackend.evidence.map((ev, idx) => (
                        <EvidenceCard key={ev.content_hash + idx} item={ev} index={idx} />
                      ))}
                    </div>
                  </Panel>
                )}
                <Panel title="Downstream analysis pending">
                  <p className="p-5 text-sm text-slate-600">
                    This live investigation has completed ingestion. Cross-source comparison and bias scoring are added in later milestones, or you can inspect the demo case.
                  </p>
                  <div className="flex flex-wrap gap-3 px-5 pb-5">
                    <button onClick={() => setSelected(samples[0].id)} className={`${button} bg-evidence text-graphite`}>
                      Load demo case
                    </button>
                    <a href="#/workspace" className={`${button} border border-canvas/20 text-canvas`}>
                      Back to workspace
                    </a>
                  </div>
                </Panel>
              </div>
            ) : (
              <>
                <p className="mb-5 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-950">
                  Illustrative case. Publications, excerpts, and metrics are fictional.
                </p>
                {page === 'timeline' && (
                  <div className="mb-5">
                    <Coverage timeline />
                  </div>
                )}
                {page === 'publishers' && (
                  <div className="mb-5">
                    <Panel title="Publication volume" meta="4 SAMPLE WEEKS">
                      <div className="grid gap-4 p-5 md:grid-cols-3">
                        {[
                          [2, 3, 3, 4],
                          [1, 2, 3, 3],
                          [1, 1, 2, 2],
                        ].map((counts, i) => (
                          <figure key={sources[i][0]} className="rounded-lg bg-graphite p-4">
                            <figcaption className="text-sm font-semibold">{sources[i][1]}</figcaption>
                            <div className="mt-3 grid grid-cols-4 gap-2">
                              {counts.map((value, j) => (
                                <div key={j} className="grid justify-items-center gap-1">
                                  <div className="flex h-20 w-full items-end justify-center border-b border-canvas/30">
                                    <span
                                      className={i === 1 ? 'w-3/5 bg-insight' : 'w-3/5 bg-evidence'}
                                      style={{ height: `${value * 25}%` }}
                                    />
                                  </div>
                                  <span className="font-mono text-xs">W{j + 1}</span>
                                  <span className="text-sm">{value}</span>
                                </div>
                              ))}
                            </div>
                          </figure>
                        ))}
                      </div>
                    </Panel>
                  </div>
                )}
                {page === 'comparison' && (
                  <>
                    <div className="mb-5 flex flex-wrap gap-2">
                      {['All findings', 'Common facts', 'Disputed facts'].map((item) => (
                        <button
                          key={item}
                          aria-pressed={claim === item}
                          onClick={() => setClaim(item)}
                          className={`${button} border border-canvas/20 bg-panel aria-pressed:border-sky-500 aria-pressed:bg-sky-100`}
                        >
                          {item}
                        </button>
                      ))}
                    </div>
                    <div className="grid gap-4 md:grid-cols-3">
                      {sources.map(([code, name, title, frame, quote], i) => (
                        <Panel key={code} title={name} meta={code}>
                          <article className="space-y-4 p-5 text-sm">
                            <h3 className="text-lg font-semibold">{title}</h3>
                            {claim !== 'Disputed facts' && (
                              <p className="rounded-md bg-sky-100 p-3">
                                <strong>Common fact:</strong> The council approved phase one.
                              </p>
                            )}
                            {claim !== 'Common facts' && (
                              <p className="rounded-md bg-amber-50 p-3">
                                <strong>Unresolved:</strong>{' '}
                                {i === 1 ? 'Cost estimate excludes future operating costs.' : 'Long-term costs are not stated.'}
                              </p>
                            )}
                            <blockquote id={`evidence-${code}`} className="border-l-2 border-[#38BDF8] pl-3 leading-6">
                              {quote}
                              <cite className="block not-italic text-slate-600">Sample excerpt · {code}-01</cite>
                            </blockquote>
                            <p>
                              <strong>Framing:</strong> {frame}
                            </p>
                            <p>
                              <strong>Coverage gap:</strong> {['Operating costs', 'Rider interviews', 'Vote breakdown'][i]}
                            </p>
                          </article>
                        </Panel>
                      ))}
                    </div>
                  </>
                )}
                {page === 'assessment' && (
                  <Panel title="Evidence-linked findings" meta="NO GLOBAL BIAS SCORE">
                    <div className="divide-y divide-canvas/20">
                      {[
                        ['Framing differences', 'Budget, civic funding, and rider access lead different reports.', 'MR'],
                        ['Loaded language', 'The Metro Review headline foregrounds questions rather than approval.', 'MR'],
                        ['Attribution', 'City Ledger cites the vote; Metro Review presents a cost estimate.', 'CL'],
                        ['Evidence strength', 'A recorded vote is more directly verifiable than an estimate.', 'CL'],
                        [
                          'Omissions and uncertainty',
                          'Operating costs are absent from the excerpts. Full articles would be needed to confirm an omission.',
                          'PW',
                        ],
                      ].map(([label, desc, code]) => (
                        <details key={label} className="px-5 py-1">
                          <summary className="flex min-h-11 cursor-pointer items-center font-semibold">{label}</summary>
                          <p className="pb-2 text-sm">{desc}</p>
                          <blockquote className="mb-3 border-l-2 border-sky-400 pl-3 text-sm">
                            {sources.find((s) => s[0] === code)?.[4]} <cite className="not-italic">· {code}-01</cite>
                          </blockquote>
                        </details>
                      ))}
                    </div>
                  </Panel>
                )}
                {page === 'publishers' && (
                  <Panel title="Coverage by publication" meta="SAMPLE HISTORY">
                    <div className="grid gap-5 p-5 md:grid-cols-3">
                      {sources.map(([code, name, , frame], i) => (
                        <div key={code} className="rounded-lg border border-canvas/20 p-4">
                          <h3 className="font-semibold">{name}</h3>
                          <p className="mt-2 text-sm">
                            {frame} · {12 - i * 3} articles
                          </p>
                          <div className="mt-3 h-2 rounded bg-slate-100">
                            <div className="h-full rounded bg-[#38BDF8]" style={{ width: `${((12 - i * 3) / 12) * 100}%` }} />
                          </div>
                          <p className="mt-3 text-sm text-slate-600">
                            Attribution: {['Council records', 'Budget estimate', 'Route proposal'][i]}
                          </p>
                        </div>
                      ))}
                    </div>
                    <p className="px-5 pb-5 text-sm text-slate-600">
                      Historical coverage patterns cannot establish whether an individual article is true.
                    </p>
                  </Panel>
                )}
                {page === 'timeline' && (
                  <Panel title="Coverage timeline" meta="ILLUSTRATIVE · UTC">
                    <ol className="space-y-5 p-5">
                      {sources.map(([code, name, title], i) => (
                        <li key={code} className="border-l-2 border-[#38BDF8] pl-4">
                          <time className={`${mono} text-slate-600`}>{['09:15', '11:40', '14:05'][i]} UTC</time>
                          <h3 className="font-semibold">{title}</h3>
                          <p className="text-sm text-slate-600">
                            {name} · {['Initial report', 'Cost estimate introduced', 'Route details added'][i]}
                          </p>
                        </li>
                      ))}
                    </ol>
                  </Panel>
                )}
                {page === 'laboratory' && (
                  <section className="rounded-xl bg-[#111827] p-5 text-white">
                    <h2 className="font-semibold">Semantic clusters</h2>
                    <p className="mt-1 text-sm text-slate-300">
                      Synthetic projection · position indicates example topic similarity
                    </p>
                    <svg
                      role="img"
                      aria-label="Example scatter plot: three clusters for funding, budget, and rider access"
                      viewBox="0 0 600 240"
                      className="mt-4 w-full rounded-lg bg-[#1E293B]"
                    >
                      <path d="M30 20v190h540M30 70h540M30 120h540M30 170h540" stroke="#F8FAFC" fill="none" />
                      {['#38BDF8', '#D6A85F', '#F8FAFC'].map((color, j) =>
                        Array.from({ length: 24 }, (_, i) => (
                          <circle
                            key={`${j}-${i}`}
                            cx={105 + j * 165 + Math.sin(i * 13) * ((i % 7) * 7)}
                            cy={95 + (j % 2) * 65 + Math.cos(i * 9) * ((i % 8) * 6)}
                            r="3"
                            fill={color}
                          />
                        )),
                      )}
                    </svg>
                    <div className="mt-4 flex flex-wrap gap-4 text-sm">
                      <span className="text-[#38BDF8]">Civic funding</span>
                      <span className="text-[#D6A85F]">Budget scrutiny</span>
                      <span className="text-canvas">Rider access</span>
                    </div>
                    <p className="mt-4 text-sm text-slate-300">
                      3 extracted sample claims · Retrieval and calibration have not been benchmarked.
                    </p>
                  </section>
                )}
              </>
            ))}
        </main>
      </div>
    </div>
  )
}
