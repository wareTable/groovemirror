import { ApiError, pollAnalysis, submitAnalysis } from './api.ts';
import type { Analysis, AnalysisSubmission, TerminalAnalysis } from './api.ts';

export type FlowOptions = {
  signal?: AbortSignal;
  onAccepted?: (creation: AnalysisSubmission) => void;
  onUpdate?: (analysis: Analysis) => void;
  pollIntervalMs?: number;
  pollTimeoutMs?: number;
};

export class StatusCheckError extends Error {
  readonly analysisId: string;

  constructor(analysisId: string, message: string) {
    super(message);
    this.name = 'StatusCheckError';
    this.analysisId = analysisId;
  }
}

function checkOptions(options: FlowOptions): number {
  const budget = options.pollTimeoutMs ?? 180_000;
  if (!Number.isInteger(budget) || budget < 1 || budget > 2_147_483_647) {
    throw new RangeError('Status timeout must be a positive integer in timer range.');
  }
  const interval = options.pollIntervalMs ?? 1_000;
  if (!Number.isInteger(interval) || interval < 1 || interval > 2_147_483_647) {
    throw new RangeError('Polling interval must be a positive integer in timer range.');
  }
  return budget;
}

/** Resume GET polling for an existing analysis; this never resends the WAV. */
export async function resumeStatus(analysisId: string, options: FlowOptions = {}): Promise<TerminalAnalysis> {
  const budget = checkOptions(options);
  options.signal?.throwIfAborted();
  const timeout = new AbortController();
  const timer = setTimeout(() => timeout.abort(), budget);
  const signal = options.signal ? AbortSignal.any([options.signal, timeout.signal]) : timeout.signal;
  try {
    return await pollAnalysis(analysisId, { signal, intervalMs: options.pollIntervalMs, onUpdate: options.onUpdate });
  } catch (error) {
    options.signal?.throwIfAborted();
    if (timeout.signal.aborted) {
      throw new StatusCheckError(analysisId, 'Still waiting for the report. Check this analysis again.');
    }
    if (error instanceof ApiError) throw new StatusCheckError(analysisId, error.message);
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

/** Submit exactly once. If status retrieval fails, retain the ID rather than uploading again. */
export async function uploadAndTrack(
  file: File, patternId: string, options: FlowOptions = {},
): Promise<TerminalAnalysis> {
  checkOptions(options);
  const accepted = await submitAnalysis(file, patternId, options.signal);
  options.onAccepted?.(accepted);
  return resumeStatus(accepted.analysis_id, options);
}
