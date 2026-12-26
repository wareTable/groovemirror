import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  ApiError, getAnalysis, listPatterns, pollAnalysis, submitAnalysis,
} from './api.ts';
import type { Analysis, RhythmReport, TerminalAnalysis, TimingMetrics } from './api.ts';

const pattern = { pattern_id: 'synthetic-test', bpm: 120 };
const created = { analysis_id: 'test/id', created_at: '2026-12-26T00:00:00Z' };
const blank = { ...created, pattern, predictions: null, report: null, lineage: null };
const stats = {
  mean_signed_error_seconds: null, mean_absolute_error_seconds: null,
  median_absolute_error_seconds: null, stddev_signed_error_seconds: null,
};
const metrics: TimingMetrics = {
  reference_count: 0, prediction_count: 0, tp: 0, fp: 0, fn: 0,
  on_time: 0, early: 0, late: 0, missed: 0, extra: 0,
  precision: 0, recall: 0, f1: 0, raw_timing: stats, adjusted_timing: stats,
};
const version = { schema_version: 1, model_version: 'test-model', preprocessing_version: 'test-dsp' } as const;
const report: RhythmReport = {
  ...pattern, ...version,
  config: { schema_version: 1, on_time_tolerance_seconds: 0.05, max_matching_window_seconds: 0.12 },
  recording_offset_seconds: 0, overall: metrics,
  per_class: { kick: metrics, snare: metrics, hihat: metrics }, timeline: [],
};
const succeeded: TerminalAnalysis = {
  ...created, pattern, status: 'succeeded', error: null, report,
  predictions: { ...version, events: [] }, lineage: { model_version: version.model_version },
};

test('reads patterns and submits WAV and pattern id as same-origin multipart', async (t) => {
  const wav = new File(['synthetic fixture'], 'fixture.wav', { type: 'audio/wav' });
  const queued = { ...created, status: 'queued' };
  const fetchMock = t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    if (url === '/api/patterns') return Response.json({ patterns: [pattern] });
    assert.equal(url, '/api/analyses');
    assert.equal(init.method, 'POST');
    assert.equal(new Headers(init.headers).has('Content-Type'), false);
    assert.ok(init.body instanceof FormData);
    assert.equal(init.body.get('audio'), wav);
    assert.equal(init.body.get('pattern_id'), pattern.pattern_id);
    return Response.json(queued, { status: 202 });
  });
  assert.deepEqual(await listPatterns(), { patterns: [pattern] });
  assert.deepEqual(await submitAnalysis(wav, pattern.pattern_id), queued);
  assert.equal(fetchMock.mock.callCount(), 2);
});

test('HTTP, network and invalid JSON errors expose no raw backend detail', async (t) => {
  const fetchMock = t.mock.method(globalThis, 'fetch', async () => new Response('private /tmp/file', { status: 503 }));
  await assert.rejects(listPatterns(), (e: unknown) => e instanceof ApiError &&
    e.status === 503 && e.message === 'The analysis service returned HTTP 503.' && e.cause === undefined);
  fetchMock.mock.mockImplementation(async () => { throw new Error('private URL'); });
  await assert.rejects(listPatterns(), { message: 'Could not reach the analysis service.', status: null });
  fetchMock.mock.mockImplementation(async () => new Response('private <html>'));
  await assert.rejects(listPatterns(), { message: 'The analysis service returned an invalid response.' });
});

test('polls through server states without inventing results; stops on success', async (t) => {
  const states: Analysis[] = [
    { ...blank, status: 'pending', error: null },
    { ...blank, status: 'queued', error: null },
    { ...blank, status: 'running', error: null },
    succeeded,
  ];
  const seen: Analysis[] = [];
  const fetchMock = t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    assert.equal(url, '/api/analyses/test%2Fid');
    assert.equal(init.cache, 'no-store');
    return Response.json(states[seen.length]);
  });
  assert.deepEqual(await pollAnalysis(created.analysis_id, { intervalMs: 1, onUpdate: (a) => seen.push(a) }), succeeded);
  assert.deepEqual(seen, states);
  assert.equal(fetchMock.mock.callCount(), 4);
});

test('stops immediately on failed and preserves the public job error', async (t) => {
  const failed: Analysis = { ...blank, status: 'failed', error: { code: 'analysis_failed', message: 'Analysis failed.' } };
  const fetchMock = t.mock.method(globalThis, 'fetch', async () => Response.json(failed));
  assert.deepEqual(await pollAnalysis(created.analysis_id), failed);
  assert.equal(fetchMock.mock.callCount(), 1);
});

test('rejects results sent before success', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ ...succeeded, status: 'running' }));
  await assert.rejects(getAnalysis(created.analysis_id), ApiError);
});

test('does not start requests for an already aborted signal', async (t) => {
  const fetchMock = t.mock.method(globalThis, 'fetch');
  await assert.rejects(pollAnalysis(created.analysis_id, { signal: AbortSignal.abort() }), { name: 'AbortError' });
  assert.equal(fetchMock.mock.callCount(), 0);
});

test('aborts an in-flight request and emits no update', async (t) => {
  const controller = new AbortController();
  const fetchMock = t.mock.method(globalThis, 'fetch', (_url: string, init: RequestInit) => {
    assert.equal(init.signal, controller.signal);
    return new Promise<Response>((_resolve, reject) => {
      controller.signal.addEventListener('abort', () => reject(controller.signal.reason), { once: true });
    });
  });
  const onUpdate = t.mock.fn();
  const pending = pollAnalysis(created.analysis_id, { signal: controller.signal, onUpdate });
  controller.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  assert.equal(fetchMock.mock.callCount(), 1);
  assert.equal(onUpdate.mock.callCount(), 0);
});

test('aborts the wait between requests without fetching again', async (t) => {
  const controller = new AbortController();
  const fetchMock = t.mock.method(globalThis, 'fetch', async () => Response.json({ ...blank, status: 'running', error: null }));
  const polling = pollAnalysis(created.analysis_id, {
    intervalMs: 60_000, signal: controller.signal,
    onUpdate: () => { setImmediate(() => controller.abort()); },
  });
  await assert.rejects(polling, { name: 'AbortError' });
  assert.equal(fetchMock.mock.callCount(), 1);
});
