# Phase 5 local prototype contract

This is a single-user, loopback-only prototype. Do not expose it to a shared or public network. The browser talks to the API through a same-origin development proxy. WAV bytes stay in a private directory, not in PostgreSQL or the web root. No feedback submission, public hosting, or production model promotion in this phase.

## Local configuration

Start from the repository root. Supply a local database URL explicitly (`GROOVEMIRROR_DATABASE_URL`) and, if needed, override `GROOVEMIRROR_REDIS_URL` (default `redis://127.0.0.1:6379/0`). Both use numeric loopback addresses. Do not put passwords in Git or include the URLs in issue logs.

Set `GROOVEMIRROR_MODEL_RUN_DIR` and `GROOVEMIRROR_MODEL_FREEZE_SHA256` explicitly; there is no default model or automatic promotion. The private upload directory defaults to `artifacts/phase5-private`, separate from the model and from the web app. A fixed `GROOVEMIRROR_RECORDING_OFFSET_SECONDS` defaults to zero and may be set within ±1 second.

## Browser API (v1)

- `GET /health` checks the API, database and queue. It can say the app is not ready without leaking connection strings.
- `GET /patterns` returns `{ "patterns": [{"pattern_id": "...", "bpm": 120}] }`. A BPM is tied to the selected versioned reference; the prototype does not stretch timestamps to arbitrary tempos.
- `POST /analyses` takes `multipart/form-data` keys `audio` (PCM WAV, up to 10 MiB and 30 seconds) and `pattern_id`. It returns HTTP 202 with `{ "analysis_id": "<UUID>", "status": "queued", "created_at": "<UTC ISO 8601>" }`. Inference is never executed by the API. Invalid inputs receive 4xx; unavailable infrastructure receives 503. Unknown analysis IDs return 404.
- `GET /analyses/{id}` adds `pattern: {pattern_id, bpm}`, `predictions`, `report`, `lineage`, and `error`. Both `predictions` (Phase 2 prediction v1) and `report` (Phase 4 score v1, including timeline) are `null` until successful. A failed job has `error: {code, message}` with a safe message. `lineage` carries the pinned model and preprocessing versions, artifact digest, and scoring config identity; the output schema never includes a filesystem path, Redis URL, or raw exception.

The browser shows 5 supported states: `pending`, `queued`, `running`, `succeeded`, `failed`. Poll only nonterminal states and cancel on unmount or a new job. Match and timeline metrics come from the worker; confidence markers use the stored class probabilities and a clearly labeled UI-only review cutoff, never a second scoring threshold.

## Internal boundaries

Python service modules live under `groovemirror_ml.phase5_*`. The settings module supplies local-only connection URIs and disk roots. PostgreSQL owns state and immutable model/pattern/config inputs; Redis only delivers an analysis UUID. Job claims and final writes use conditional state transitions, and neither duplicate delivery nor a retry can replace a terminal result. Pin the artifact before enqueue, verify the exact digest before inference, and fail the job if it is missing or changed. A local demonstration can explicitly select a pinned candidate/fixture without promoting it for production. No holdout audio is used in development or smoke tests.
