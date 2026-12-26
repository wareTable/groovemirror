# Web transport foundation

Run `npm ci`, `npm run typecheck`, and `npm test` in this directory. The tests use Node's test runner and mocked `fetch`; they do not need the API, a WAV recording, or a browser.

The client calls relative `/api` URLs. Vite's loopback development proxy strips `/api`, forwards to `http://127.0.0.1:8000`, and preserves the browser's Host for the API's Host/Origin check. There is no page entry point, build, or deployment in this increment.

Use `listPatterns` for the pattern selector, `submitAnalysis` to upload a WAV, and `getAnalysis` or `pollAnalysis` to read status. Give polling an `AbortSignal` and abort it when replacing the current job or unmounting its consumer. Polling stops on either terminal state, HTTP/transport failure, or cancellation; it does not retry failed requests. Use the server's predictions and report only after `succeeded`.

Use `createTimeline` to turn a successful response into the data for three instrument lanes. The adjusted times drive positions; the original report still supplies raw times and all results. Predictions with a score below 0.60 can be marked for review without changing any label or timing status. Unlabelled candidates are separate from the scored lanes. The cutoff is for display only and the scores are not calibrated confidence.

Use `uploadAndTrack` for the normal upload flow. Save `onAccepted`'s analysis ID before the first status check, so a disconnected or timed-out request can use `resumeStatus` without submitting the recording again. Stopping a status check does not stop the queued worker job. A transport error or a polling timeout is separate from an analysis whose server status is `failed`.
