import assert from 'node:assert/strict';
import { test } from 'node:test';
import { resumeStatus, StatusCheckError, uploadAndTrack } from './analysisFlow.ts';

const accepted = { analysis_id: 'example', status: 'queued', created_at: '2026-12-26T00:00:00Z' };
const file = new File(['synthetic fixture'], 'fixture.wav', { type: 'audio/wav' });
const queued = {
  ...accepted, pattern: { pattern_id: 'synthetic-test', bpm: 120 },
  predictions: null, report: null, lineage: null, error: null,
};
const failed = { ...queued, status: 'failed', error: { code: 'worker_timeout', message: 'Analysis took too long.' } };

test('a lost status response keeps the accepted ID and resumes with GET only', async (t) => {
  const requests: string[] = [];
  const mock = t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    requests.push(`${init.method ?? 'GET'} ${url}`);
    if (init.method === 'POST') return Response.json(accepted, { status: 202 });
    return new Response('private error', { status: 503 });
  });
  const onAccepted = t.mock.fn();
  await assert.rejects(uploadAndTrack(file, queued.pattern.pattern_id, { onAccepted }),
    (error: unknown) => error instanceof StatusCheckError && error.analysisId === accepted.analysis_id &&
      !error.message.includes('private error'));
  assert.equal(onAccepted.mock.callCount(), 1);
  mock.mock.mockImplementation(async (url: string, init: RequestInit) => {
    requests.push(`${init.method ?? 'GET'} ${url}`);
    return Response.json(failed);
  });
  assert.deepEqual(await resumeStatus(accepted.analysis_id), failed);
  assert.deepEqual(requests, ['POST /api/analyses', 'GET /api/analyses/example', 'GET /api/analyses/example']);
});

test('polling ends on a deadline without turning the server job into a failure', async (t) => {
  const mock = t.mock.method(globalThis, 'fetch', async () => Response.json(queued));
  const seen: string[] = [];
  await assert.rejects(resumeStatus(accepted.analysis_id, {
    pollTimeoutMs: 50, pollIntervalMs: 60_000, onUpdate: (status) => seen.push(status.status),
  }), (error: unknown) => error instanceof StatusCheckError &&
    error.analysisId === accepted.analysis_id && error.message.includes('Check this analysis again'));
  assert.equal(mock.mock.callCount(), 1);
  assert.deepEqual(seen, ['queued']);
});

test('cancelling the status check from the accepted callback sends no further request', async (t) => {
  const controller = new AbortController();
  const mock = t.mock.method(globalThis, 'fetch', async () => Response.json(accepted, { status: 202 }));
  await assert.rejects(uploadAndTrack(file, queued.pattern.pattern_id, {
    signal: controller.signal, onAccepted: () => controller.abort(),
  }), { name: 'AbortError' });
  assert.equal(mock.mock.callCount(), 1);
});

test('invalid polling options are rejected before submission', async (t) => {
  const mock = t.mock.method(globalThis, 'fetch');
  await assert.rejects(uploadAndTrack(file, queued.pattern.pattern_id, { pollIntervalMs: 0 }), RangeError);
  await assert.rejects(uploadAndTrack(file, queued.pattern.pattern_id, { pollTimeoutMs: NaN }), RangeError);
  assert.equal(mock.mock.callCount(), 0);
});
