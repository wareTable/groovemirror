# Score a drum pattern locally

The scorer takes a reference pattern and a saved Phase 2 prediction JSON. It does not listen to the WAV again or retrain the model. It tells you which hits matched, which came early or late, and which were missed or extra.

## Try the synthetic example

From the repository root, with the environment from the [README](../README.md):

```powershell
New-Item -ItemType Directory -Force artifacts | Out-Null
.\.venv\Scripts\python.exe -m groovemirror_ml.rhythm_cli --pattern examples/rhythm/patterns/synthetic-rock-120.json --predictions examples/rhythm/predictions/synthetic-rock-120.json --config configs/rhythm_scoring.yaml --recording-offset-seconds 0.02 --output artifacts/rhythm-demo.json
```

The example is hand-authored, not an evaluation of audio or a trained model. With the defaults and the 20 ms offset above, the scorer reports 8 on-time, 1 early, 2 late, 1 missed and 2 extra hits. The integration test runs the same command twice and checks that the JSON is identical. Use a different output path to run it again; the scorer leaves both input files unchanged.

## What the scorer compares

A reference JSON has `schema_version: 1`, a `pattern_id`, a positive `bpm`, and `events`. Each event is one `instrument` (`kick`, `snare`, or `hihat`) and its `time_seconds` from the start of the pattern. BPM tells you the tempo the pattern was built for; the scorer uses the explicit timestamps and does not stretch them to fit the player. Different instruments can share a timestamp. Exact duplicates of the same reference instrument at the same time are rejected so the expected hit count is unambiguous.

The [Phase 2 prediction schema](phase2-classifier.md#prediction-json-schema-1) has one candidate row per time and a list of predicted labels. Both JSON inputs reject duplicate object keys rather than silently taking the last value. A multi-label row counts once for each indicated instrument. A row with no labels does not count as a hit. The scorer uses the given labels, not new thresholds on the probabilities. Repeated predictions for one instrument stay separate and can count as extras.

For each instrument, the scorer matches as many hits as possible within the window, then minimizes total absolute timing error. Ties use the shared matcher's deterministic order. The default config makes the windows inclusive:

| Status | Meaning |
| --- | --- |
| `on_time` | A match within ±50 ms after calibration. |
| `early` / `late` | A match outside ±50 ms but within ±120 ms, classified by the sign of its error. |
| `missed` | A reference hit with no one-to-one match. |
| `extra` | A predicted hit with no one-to-one match. |

Change the tolerances in a copy of the versioned config. A positive recording offset represents a known recording delay: `adjusted time = raw prediction time − recording offset`. The default is zero. Choose an offset from an independent latency check, not from the mean of the player's errors. The report includes raw and adjusted times and errors so you can see exactly what calibration changed. It does not automatically correct a player who consistently rushes or drags.

## Read the JSON report

Report schema v1 includes the pattern ID and BPM, prediction model and preprocessing versions, config and applied offset, `overall` totals, `per_class` metrics, and the event `timeline`. The timeline records the original zero-based indices into the reference and prediction files. Opposite sides of missed or extra rows are `null`, as are undefined timing statistics when there are no matched hits.

Precision, recall and F1 describe hit matching, including early and late matches. Overall scores use pooled counts across instruments. Timing statistics describe matched hits and report mean signed error, mean and median absolute error, and population standard deviation in seconds. A positive signed error means late; negative means early. These numbers describe this comparison with this pattern, not a general score for musical ability.
