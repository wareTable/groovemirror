import type { Instrument, Predictions, RhythmReport, TimelineEntry } from './api.ts';

/** Display order is independent of matching, which is already final on the server. */
export const INSTRUMENTS = ['kick', 'snare', 'hihat'] as const;
export const REVIEW_SCORE_CUTOFF = 0.6;

type Point = { time: number; position: number };
export type TimelineRow = {
  entry: TimelineEntry;
  expected: Point | null;
  detected: Point | null;
  score: number | null;
  review: boolean;
};
export type TimelineView = {
  startSeconds: number;
  endSeconds: number;
  lanes: Record<Instrument, TimelineRow[]>;
  /** Detected candidates without emitted labels, excluded by the scorer. */
  unlabelled: { predictionIndex: number; rawTimeSeconds: number; topScore: number }[];
};

function requireNumber(value: unknown, message: string): asserts value is number {
  if (typeof value !== 'number' || !Number.isFinite(value)) throw new TypeError(message);
}

/** Map existing Phase 2/4 results to timeline positions; never rescore or change labels. */
export function createTimeline(
  report: RhythmReport,
  predictions: Predictions,
  reviewCutoff = REVIEW_SCORE_CUTOFF,
): TimelineView {
  if (!Number.isFinite(reviewCutoff) || reviewCutoff < 0 || reviewCutoff > 1) {
    throw new RangeError('The review score cutoff must be between 0 and 1.');
  }
  if (report.model_version !== predictions.model_version ||
      report.preprocessing_version !== predictions.preprocessing_version) {
    throw new TypeError('The prediction and report versions do not match.');
  }
  let startSeconds = 0;
  let endSeconds = 0;
  for (const row of report.timeline) {
    for (const time of [row.reference_time_seconds, row.adjusted_prediction_time_seconds]) {
      if (time === null) continue;
      requireNumber(time, 'The timeline contains an invalid timestamp.');
      startSeconds = Math.min(startSeconds, time);
      endSeconds = Math.max(endSeconds, time);
    }
  }
  // A single time zero (or no events) still needs a nonzero plotting domain.
  if (startSeconds === endSeconds) endSeconds = startSeconds + 1;
  const span = endSeconds - startSeconds;
  const point = (time: number | null): Point | null => time === null ? null : {
    time, position: (time - startSeconds) / span,
  };
  const lanes: TimelineView['lanes'] = { kick: [], snare: [], hihat: [] };
  for (const entry of report.timeline) {
    if (!INSTRUMENTS.includes(entry.instrument)) throw new TypeError('Unknown timeline instrument.');
    let score = null;
    if (entry.prediction_index !== null) {
      const event = predictions.events[entry.prediction_index];
      if (!event?.labels.includes(entry.instrument) || event.time_seconds !== entry.raw_prediction_time_seconds) {
        throw new TypeError('The timeline does not link to the prediction event.');
      }
      const probability = event.probabilities[entry.instrument];
      requireNumber(probability, 'The prediction score is invalid.');
      if (probability < 0 || probability > 1) throw new RangeError('The prediction score is outside [0, 1].');
      score = probability;
    }
    lanes[entry.instrument].push({
      entry, expected: point(entry.reference_time_seconds),
      detected: point(entry.adjusted_prediction_time_seconds), score,
      review: score !== null && score < reviewCutoff,
    });
  }
  const unlabelled: TimelineView['unlabelled'] = [];
  for (const [predictionIndex, event] of predictions.events.entries()) {
    if (event.labels.length) continue;
    requireNumber(event.time_seconds, 'The prediction contains an invalid timestamp.');
    const topScore = Math.max(...INSTRUMENTS.map((instrument) => event.probabilities[instrument]));
    requireNumber(topScore, 'The prediction score is invalid.');
    unlabelled.push({ predictionIndex, rawTimeSeconds: event.time_seconds, topScore });
  }
  return { startSeconds, endSeconds, lanes, unlabelled };
}
