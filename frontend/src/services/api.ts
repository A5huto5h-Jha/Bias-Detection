export type Modality = 'text' | 'ocr' | 'image' | 'audio' | 'video'
export type InputType = 'url' | 'text' | 'image' | 'screenshot' | 'audio' | 'video'
export type InvestigationStatus = 'queued' | 'running' | 'done' | 'failed'

export interface EvidenceLocation {
  char_start?: number
  char_end?: number
  extraction_path?: string
  extraction_status?: string
  title?: string | null
  author?: string | null
  publisher?: string | null
  [key: string]: unknown
}

export interface CanonicalEvidence {
  id?: string | null
  modality: Modality
  text: string
  source_reference: string
  published_at?: string | null
  retrieved_at: string
  location_within_source: EvidenceLocation
  extraction_confidence: number
  content_hash: string
}

export interface InvestigationResponse {
  id: string
  input_type: InputType
  submitted_url?: string | null
  submitted_text?: string | null
  status: InvestigationStatus
  progress: number
  error_message?: string | null
  evidence: CanonicalEvidence[]
  created_at: string
  updated_at: string
}

export interface InvestigationCreateRequest {
  input_type: InputType
  submitted_url?: string | null
  submitted_text?: string | null
}

export interface HealthResponse {
  status: string
  app_name: string
  environment: string
  version: string
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/+$/, '')

async function parseError(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown; message?: string }
    if (typeof body.detail === 'string') return body.detail
    if (Array.isArray(body.detail) && body.detail.length > 0) {
      const first = body.detail[0] as { msg?: string }
      if (first?.msg) return first.msg
    }
    if (typeof body.message === 'string') return body.message
  } catch {
    // Fall back to HTTP status text if body is not JSON
  }
  return `Request failed with HTTP ${res.status}`
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`)
  if (!res.ok) throw new Error(await parseError(res))
  return (await res.json()) as HealthResponse
}

export async function listInvestigations(): Promise<InvestigationResponse[]> {
  const res = await fetch(`${API_BASE}/investigations`)
  if (!res.ok) throw new Error(await parseError(res))
  return (await res.json()) as InvestigationResponse[]
}

export async function createInvestigation(
  payload: InvestigationCreateRequest,
): Promise<InvestigationResponse> {
  const res = await fetch(`${API_BASE}/investigations`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw new Error(await parseError(res))
  return (await res.json()) as InvestigationResponse
}

export async function getInvestigation(id: string): Promise<InvestigationResponse> {
  const res = await fetch(`${API_BASE}/investigations/${encodeURIComponent(id)}`)
  if (!res.ok) throw new Error(await parseError(res))
  return (await res.json()) as InvestigationResponse
}
