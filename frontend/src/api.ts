import type {
  ApiErrorShape,
  ArtifactSummary,
  CorruptionProtocol,
  CsvRow,
  HealthResponse,
  InferenceResponse,
  ModelInfo,
  SamplePage,
  SampleSummary,
} from './types';

const configuredBase = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '';
const API_BASE = configuredBase.replace(/\/$/, '');
const routeSegments = ['workspace', 'robustness', 'uncertainty', 'research', 'cases', 'methodology'];

export function appBasePath(pathname = window.location.pathname): string {
  const routePattern = new RegExp(`/(?:${routeSegments.join('|')})(?:/|$)`);
  const routeStart = pathname.search(routePattern);
  if (routeStart >= 0) return pathname.slice(0, routeStart + 1);
  if (pathname.endsWith('/')) return pathname;
  const lastSlash = pathname.lastIndexOf('/');
  return lastSlash >= 0 ? pathname.slice(0, lastSlash + 1) : '/';
}

export function stripAppBase(pathname: string): string {
  const base = appBasePath(pathname);
  const remainder = pathname.startsWith(base) ? pathname.slice(base.length) : pathname.replace(/^\//, '');
  return remainder ? `/${remainder.replace(/^\//, '')}` : '/';
}

export function appHref(path: string): string {
  const base = appBasePath();
  if (!path || path === '/') return base;
  return `${base}${path.replace(/^\/+/, '')}`;
}
export class ApiError extends Error {
  status: number;
  code: string;
  details: Record<string, unknown>;

  constructor(status: number, payload: ApiErrorShape, fallback: string) {
    super(payload.message || fallback);
    this.name = 'ApiError';
    this.status = status;
    this.code = payload.error || 'request_failed';
    this.details = payload.details || {};
  }
}

export function apiUrl(path: string): string {
  if (API_BASE) return `${API_BASE}${path.startsWith('/') ? path : `/${path}`}`;
  return appHref(path.startsWith('/') ? path : `/${path}`);
}

async function parseResponse(response: Response): Promise<unknown> {
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    return response.json();
  }
  return response.text();
}

export async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(apiUrl(path), {
      ...init,
      headers: {
        Accept: 'application/json',
        ...(init?.headers || {}),
      },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Network request failed';
    throw new ApiError(0, { error: 'backend_unavailable', message }, message);
  }
  const payload = await parseResponse(response);
  if (!response.ok) {
    throw new ApiError(
      response.status,
      (typeof payload === 'object' && payload !== null ? payload : {}) as ApiErrorShape,
      `Request failed with status ${response.status}`,
    );
  }
  return payload as T;
}

export async function requestText(path: string, signal?: AbortSignal): Promise<string> {
  let response: Response;
  try {
    response = await fetch(apiUrl(path), { signal, headers: { Accept: 'text/plain, application/json' } });
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    const message = error instanceof Error ? error.message : 'Network request failed';
    throw new ApiError(0, { error: 'backend_unavailable', message }, message);
  }
  const payload = await response.text();
  if (!response.ok) {
    let parsed: ApiErrorShape = {};
    try {
      parsed = JSON.parse(payload) as ApiErrorShape;
    } catch {
      // Keep the server's status when a non-JSON response is returned.
    }
    throw new ApiError(response.status, parsed, `Request failed with status ${response.status}`);
  }
  return payload;
}

export async function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/health');
}

export async function getModelInfo(): Promise<ModelInfo> {
  return requestJson<ModelInfo>('/api/model/info');
}

export async function getCorruptionProtocol(): Promise<CorruptionProtocol> {
  const body = await requestJson<{ protocol: CorruptionProtocol }>('/api/corruptions');
  return body.protocol;
}

export async function getArtifacts(): Promise<ArtifactSummary[]> {
  const body = await requestJson<{ artifacts: ArtifactSummary[] }>('/api/research/artifacts');
  return body.artifacts;
}

export async function getSamplePage(params: { split?: string; offset?: number; limit?: number } = {}): Promise<SamplePage> {
  const search = new URLSearchParams({
    split: params.split || 'Test',
    offset: String(params.offset || 0),
    limit: String(params.limit || 100),
  });
  return requestJson<SamplePage>(`/api/samples?${search.toString()}`);
}

export async function getSamples(params: { split?: string; offset?: number; limit?: number } = {}): Promise<SampleSummary[]> {
  const body = await getSamplePage(params);
  return body.samples;
}

export async function runInference(input: { sampleId?: string; file?: File; signal?: AbortSignal }): Promise<InferenceResponse> {
  if (input.file) {
    const form = new FormData();
    form.append('file', input.file, input.file.name);
    form.append('include_assets', 'true');
    return requestJson<InferenceResponse>('/api/inference', { method: 'POST', body: form, signal: input.signal });
  }
  return requestJson<InferenceResponse>('/api/inference', {
    method: 'POST',
    signal: input.signal,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sample_id: input.sampleId, include_assets: true }),
  });
}

export async function runRobustness(input: {
  sampleId?: string;
  file?: File;
  corruption: string;
  value: number;
  signal?: AbortSignal;
}): Promise<InferenceResponse> {
  if (input.file) {
    const form = new FormData();
    form.append('file', input.file, input.file.name);
    form.append('corruption', input.corruption);
    form.append('value', String(input.value));
    form.append('include_assets', 'true');
    return requestJson<InferenceResponse>('/api/robustness/simulate', { method: 'POST', body: form, signal: input.signal });
  }
  return requestJson<InferenceResponse>('/api/robustness/simulate', {
    method: 'POST',
    signal: input.signal,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sample_id: input.sampleId, corruption: input.corruption, value: input.value, include_assets: true }),
  });
}

export async function getArtifactResource(artifactId: string, reference: string, signal?: AbortSignal): Promise<string> {
  return requestText(`/api/research/artifacts/${encodeURIComponent(artifactId)}/resource/${reference.split('/').map(encodeURIComponent).join('/')}`, signal);
}

export async function getArtifactJson<T>(artifactId: string, reference: string, signal?: AbortSignal): Promise<T> {
  const text = await getArtifactResource(artifactId, reference, signal);
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new ApiError(200, { error: 'invalid_artifact', message: `Artifact ${reference} is not valid JSON` }, 'Invalid artifact JSON');
  }
}

export async function getArtifactCsv(artifactId: string, reference: string, signal?: AbortSignal): Promise<CsvRow[]> {
  const text = await getArtifactResource(artifactId, reference, signal);
  return parseCsv(text);
}

function parseCsv(text: string): CsvRow[] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    const next = text[index + 1];
    if (character === '"' && quoted && next === '"') {
      cell += '"';
      index += 1;
    } else if (character === '"') {
      quoted = !quoted;
    } else if (character === ',' && !quoted) {
      row.push(cell);
      cell = '';
    } else if ((character === '\n' || character === '\r') && !quoted) {
      if (character === '\r' && next === '\n') index += 1;
      row.push(cell);
      if (row.some((value) => value.length > 0)) rows.push(row);
      row = [];
      cell = '';
    } else {
      cell += character;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  if (rows.length < 2) return [];
  const headers = rows[0].map((header) => header.trim());
  return rows.slice(1).map((values) => Object.fromEntries(headers.map((header, index) => [header, (values[index] || '').trim()])));
}
