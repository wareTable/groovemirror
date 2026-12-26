import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { Predictions, RhythmReport, TimelineEntry, TimingMetrics } from './api.ts';
import { createTimeline } from './timeline.ts';

const identity = { schema_version: 1, model_version: 'synthetic', preprocessing_version: 'test-dsp' } as const;
const stats = { mean_signed_error_seconds: null, mean_absolute_error_seconds: null,
  median_absolute_error_seconds: null, stddev_signed_error_seconds: null };
const metrics: TimingMetrics = {
  on_time: 0, early: 0, late: 0, missed: 0, extra: 0, reference_count: 0, prediction_count: 0,
  tp: 0, fp: 0, fn: 0, precision: 0, recall: 0, f1: 0, raw_timing: stats, adjusted_timing: stats,
};
const report: RhythmReport = {
  ...identity, pattern_id: 'synthetic-test', bpm: 120, recording_offset_seconds: 0.1,
  config: { schema_version: 1, on_time_tolerance_seconds: 0.05, max_matching_window_seconds: 0.12 },
  per_class: { kick: metrics, snare: metrics, hihat: metrics }, overall: metrics, timeline: [],
};
const matched: TimelineEntry = {
  instrument: 'kick', status: 'early', reference_index: 0, prediction_index: 0,
  reference_time_seconds: 0, raw_prediction_time_seconds: 0.02, adjusted_prediction_time_seconds: -0.08,
  raw_error_seconds: 0.02, adjusted_error_seconds: -0.08,
};
const predictions: Predictions = { ...identity, events: [
  { time_seconds: 0.02, labels: ['kick', 'snare'], probabilities: { kick: 0.52, snare: 0.6, hihat: 0.1 } },
  { time_seconds: 0.02, labels: ['kick'], probabilities: { kick: 0.92, snare: 0.21, hihat: 0.2 } },
  { time_seconds: 0.8, labels: [], probabilities: { kick: 0.33, snare: 0.41, hihat: 0.1 } },
] };

test('preserves calibration, simultaneous labels, duplicate times, and unmatched rows', () => {
  const extra: TimelineEntry = {
    ...matched, status: 'extra', prediction_index: 1, reference_index: null, reference_time_seconds: null,
    raw_error_seconds: null, adjusted_error_seconds: null,
  };
  const missed: TimelineEntry = {
    ...matched, instrument: 'hihat', status: 'missed', reference_index: 2, prediction_index: null,
    reference_time_seconds: 1, raw_prediction_time_seconds: null, adjusted_prediction_time_seconds: null,
    raw_error_seconds: null, adjusted_error_seconds: null,
  };
  const timeline: TimelineEntry[] = [matched, { ...matched, instrument: 'snare', reference_index: 1 }, extra, missed];
  const input = structuredClone({ ...report, timeline });
  const result = createTimeline(input, predictions);
  assert.equal(result.startSeconds, -0.08);
  assert.equal(result.endSeconds, 1);
  assert.deepEqual(result.lanes.kick.map((row) => row.entry.prediction_index), [0, 1]);
  assert.deepEqual(result.lanes.kick[0]?.detected, { time: -0.08, position: 0 });
  assert.equal(result.lanes.kick[0]?.score, 0.52);
  assert.equal(result.lanes.kick[0]?.review, true);
  assert.equal(result.lanes.kick[1]?.expected, null);
  assert.equal(result.lanes.snare[0]?.review, false);
  assert.equal(result.lanes.hihat[0]?.detected, null);
  assert.equal(result.lanes.hihat[0]?.expected?.position, 1);
  assert.deepEqual(result.unlabelled, [{ predictionIndex: 2, rawTimeSeconds: 0.8, topScore: 0.41 }]);
  assert.deepEqual(input, { ...report, timeline });
});

test('empty session has stable axes and empty lanes', () => {
  assert.deepEqual(createTimeline(report, { ...identity, events: [] }), {
    startSeconds: 0, endSeconds: 1, lanes: { kick: [], snare: [], hihat: [] }, unlabelled: [],
  });
});

test('rejects inconsistent prediction data instead of inventing confidence', () => {
  assert.throws(() => createTimeline({ ...report, model_version: 'another-model' }, predictions), /versions/);
  assert.throws(() => createTimeline({ ...report, timeline: [{ ...matched, prediction_index: 2 }] }, predictions), /link/);
  assert.throws(() => createTimeline(report, predictions, -0.2), /cutoff/);
});
