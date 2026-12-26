export type Instrument = 'kick' | 'snare' | 'hihat';
export type InProgressStatus = 'pending' | 'queued' | 'running';
export type AnalysisStatus = InProgressStatus | 'succeeded' | 'failed';
export type Pattern = { pattern_id: string; bpm: number };
export type PatternList = { patterns: Pattern[] };
export type AnalysisSubmission = { analysis_id: string; status: AnalysisStatus; created_at: string };
export type AnalysisError = { code: string; message: string };

export type Predictions = {
  schema_version: 1;
  model_version: string;
  preprocessing_version: string;
  events: {
    time_seconds: number;
    probabilities: Record<Instrument, number>;
    labels: Instrument[];
  }[];
};

export type TimingStatus = 'on_time' | 'early' | 'late' | 'missed' | 'extra';
export type TimelineEntry = {
  instrument: Instrument;
  status: TimingStatus;
  reference_index: number | null;
  prediction_index: number | null;
  reference_time_seconds: number | null;
  raw_prediction_time_seconds: number | null;
  adjusted_prediction_time_seconds: number | null;
  raw_error_seconds: number | null;
  adjusted_error_seconds: number | null;
};
export type TimingStats = {
  mean_signed_error_seconds: number | null;
  mean_absolute_error_seconds: number | null;
  median_absolute_error_seconds: number | null;
  stddev_signed_error_seconds: number | null;
};
export type TimingMetrics = Record<TimingStatus, number> & {
  reference_count: number;
  prediction_count: number;
  tp: number;
  fp: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  raw_timing: TimingStats;
  adjusted_timing: TimingStats;
};
export type RhythmReport = Pattern & {
  schema_version: 1;
  model_version: string;
  preprocessing_version: string;
  config: {
    schema_version: 1;
    on_time_tolerance_seconds: number;
    max_matching_window_seconds: number;
  };
  recording_offset_seconds: number;
  per_class: Record<Instrument, TimingMetrics>;
  overall: TimingMetrics;
  timeline: TimelineEntry[];
};

/** Public subset of worker lineage; a deployment may omit individual keys. */
export type AnalysisLineage = {
  model_version?: string;
  preprocessing_version?: string;
  freeze_sha256?: string;
  artifact_sha256?: string;
  model_kind?: string;
  audio_sha256?: string;
  pattern_sha256?: string;
  scoring_config_sha256?: string;
  recording_offset_seconds?: number;
};
type AnalysisBase = { analysis_id: string; pattern: Pattern; created_at: string };
type Unfinished = { predictions: null; report: null; lineage: null };
export type TerminalAnalysis = AnalysisBase & (
  | ({ status: 'failed'; error: AnalysisError } & Unfinished)
  | { status: 'succeeded'; error: null; predictions: Predictions; report: RhythmReport; lineage: AnalysisLineage }
);
export type Analysis = TerminalAnalysis | (AnalysisBase & Unfinished & {
  status: InProgressStatus;
  error: null;
});

export class ApiError extends Error {
  readonly status: number | null;

  constructor(status: number | null, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function invalidResponse(): never {
  throw new ApiError(null, 'The analysis service returned an invalid response.');
}

async function request(path: string, init: RequestInit = {}): Promise<unknown> {
  init.signal?.throwIfAborted();
  let response: Response;
  try {
    response = await fetch(`/api${path}`, { ...init, headers: { Accept: 'application/json' } });
  } catch {
    init.signal?.throwIfAborted();
    throw new ApiError(null, 'Could not reach the analysis service.');
  }
  init.signal?.throwIfAborted();
  if (!response.ok) {
    // Do not expose backend error bodies, exception messages or internal paths.
    throw new ApiError(response.status, `The analysis service returned HTTP ${response.status}.`);
  }
  try {
    const data: unknown = await response.json();
    init.signal?.throwIfAborted();
    return data;
  } catch {
    init.signal?.throwIfAborted();
    return invalidResponse();
  }
}

const statuses: readonly string[] = ['pending', 'queued', 'running', 'succeeded', 'failed'];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isPattern(value: unknown): value is Pattern {
  return isRecord(value) && typeof value.pattern_id === 'string' &&
    typeof value.bpm === 'number' && Number.isFinite(value.bpm) && value.bpm > 0;
}

function isSubmission(value: unknown): value is AnalysisSubmission & Record<string, unknown> {
  return isRecord(value) && typeof value.analysis_id === 'string' && value.analysis_id.length > 0 &&
    typeof value.created_at === 'string' && typeof value.status === 'string' && statuses.includes(value.status);
}

export async function listPatterns(signal?: AbortSignal): Promise<PatternList> {
  const data = await request('/patterns', { signal });
  if (!isRecord(data) || !Array.isArray(data.patterns) || !data.patterns.every(isPattern)) {
    return invalidResponse();
  }
  return { patterns: data.patterns };
}

export async function submitAnalysis(audio: File, patternId: string, signal?: AbortSignal): Promise<AnalysisSubmission> {
  const body = new FormData();
  body.append('audio', audio);
  body.append('pattern_id', patternId);
  const data = await request('/analyses', { method: 'POST', body, signal });
  if (!isSubmission(data)) return invalidResponse();
  return data;
}

export async function getAnalysis(analysisId: string, signal?: AbortSignal): Promise<Analysis> {
  const data = await request(`/analyses/${encodeURIComponent(analysisId)}`, { signal, cache: 'no-store' });
  if (!isSubmission(data) || data.analysis_id !== analysisId || !isPattern(data.pattern)) {
    return invalidResponse();
  }
  const { status, predictions, report, lineage, error } = data;
  if (status === 'succeeded') {
    if (!isRecord(predictions) || predictions.schema_version !== 1 || !Array.isArray(predictions.events) ||
        !isRecord(report) || report.schema_version !== 1 || !Array.isArray(report.timeline) ||
        !isRecord(lineage) || error !== null) return invalidResponse();
  } else {
    if (predictions !== null || report !== null || lineage !== null) return invalidResponse();
    if (status === 'failed') {
      if (!isRecord(error) || typeof error.code !== 'string' || typeof error.message !== 'string') {
        return invalidResponse();
      }
    } else if (error !== null) return invalidResponse();
  }
  // Envelope and version checked; nested prediction/report fields follow the local API's v1 schema.
  return data as unknown as Analysis;
}

export type PollOptions = {
  signal?: AbortSignal;
  intervalMs?: number;
  onUpdate?: (analysis: Analysis) => void;
};

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  signal?.throwIfAborted();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', abort);
      resolve();
    }, ms);
    function abort() {
      clearTimeout(timer);
      reject(signal?.reason);
    }
    signal?.addEventListener('abort', abort, { once: true });
  });
}

/** Fetch immediately, then sequentially until terminal state, cancellation, or request error. */
export async function pollAnalysis(analysisId: string, options: PollOptions = {}): Promise<TerminalAnalysis> {
  const { signal, intervalMs = 1_000, onUpdate } = options;
  if (!Number.isInteger(intervalMs) || intervalMs < 1 || intervalMs > 2_147_483_647) {
    throw new RangeError('Polling interval must be a positive integer in timer range.');
  }
  while (true) {
    const analysis = await getAnalysis(analysisId, signal);
    signal?.throwIfAborted();
    onUpdate?.(analysis);
    signal?.throwIfAborted();
    if (analysis.status === 'failed' || analysis.status === 'succeeded') return analysis;
    await delay(intervalMs, signal);
  }
}
