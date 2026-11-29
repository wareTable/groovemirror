# Phase 3: reproduce a development run on Windows CPU

Run this from the repository root in PowerShell. Use a clean checkout with a fresh local DVC cache and local MLflow store for the first run. DVC runs in local `no_scm` mode: Git versions the stage definitions and dataset manifest, while DVC keeps its generated lock and cache in the checkout. No DVC remote or hosted MLflow service is needed. These are train/validation development runs, not holdout results or model promotion.

## Install and stage

Use x64 CPython 3.12. The Windows dependency snapshot pins the CPU PyTorch wheel. If the Python launcher does not list 3.12, use the absolute path to a 3.12 interpreter to create the environment.

```powershell
py -3.12 -m venv .venv
$Python = '.\.venv\Scripts\python.exe'
$Dvc = '.\.venv\Scripts\dvc.exe'
& $Python --version
& $Python -m pip install -r requirements-phase3.lock.txt
& $Python -m pip install --no-deps -e .
& $Python -m pip check
& $Python -c "import torch; print(torch.__version__); assert torch.version.cuda is None"
```

Read the [dataset and licensing notes](dataset-notes.md). Point `$SourceRoot` at the existing directory that contains `data/raw/idmt/audio/` and `data/raw/idmt/annotation_xml/`, outside the clean checkout. Do not copy the archive or entire corpus into the worktree. Stage only the development payload selected by the pinned Phase 2 manifest. Keep the source immutable, and keep input payloads and all output bundles private and outside Git.

```powershell
$SourceRoot = 'C:\path\to\local\IDMT-source'
& $Python -m groovemirror_ml.phase3_data stage --source-root $SourceRoot --manifest data/manifests/idmt-phase2-splits.json --output data/local/phase3-dev
```

The staged tree must contain no held-out audio or labels. If staging or validation fails, fix the source path or file integrity issue before continuing. Do not run a Phase 2 holdout evaluation as part of setup.

## Check the DVC stage behavior

Activate the environment through `PATH` for DVC subprocesses. Keep all logs and snapshots under the ignored `artifacts/` tree. Check each command's exit code; stop on failure.

```powershell
$env:PATH = "$((Resolve-Path .\.venv\Scripts).Path);$env:PATH"
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
New-Item -ItemType Directory artifacts/phase3-repro
& $Dvc repro 2>&1 | Tee-Object artifacts/phase3-repro/first.log
Copy-Item -Recurse artifacts/phase3-pipeline artifacts/phase3-repro/first
Copy-Item artifacts/phase3-mlflow/receipt.json artifacts/phase3-repro/first-receipt.json
& $Dvc repro 2>&1 | Tee-Object artifacts/phase3-repro/unchanged.log
```

On a fresh cache, expect `validate`, `preprocess`, `train`, `evaluate` and `track` to execute. The first four write `validated.json`, `patches/`, `candidate/` and `validation.json`, respectively, under `artifacts/phase3-pipeline/`. Tracking writes `artifacts/phase3-mlflow/receipt.json`. On the unchanged rerun, expect all five stages to be up to date, and the receipt to stay unchanged. Save the logs to distinguish an actual stage command from a cache hit.

Now edit only `tolerance_seconds` in `configs/phase3/evaluation.yaml`, for example from `0.05` to `0.04`. Leave every input, training setting and source file unchanged.

```powershell
& $Dvc repro 2>&1 | Tee-Object artifacts/phase3-repro/tolerance.log
Copy-Item -Recurse artifacts/phase3-pipeline artifacts/phase3-repro/tolerance
Copy-Item artifacts/phase3-mlflow/receipt.json artifacts/phase3-repro/tolerance-receipt.json
& $Python scripts/verify_phase3.py artifacts/phase3-repro/first artifacts/phase3-repro/tolerance --tolerance-change
```

Expect only `evaluate` and `track` to execute for a tolerance not used before in this cache. Check the log for those two commands and for `train` being skipped: identical weights alone do not prove the fit was skipped. The report must carry the new tolerance; patch metrics and weights should stay identical. Event metrics may change (or remain equal if no match crosses the tolerance boundary). The local receipt links the report hash to its MLflow run; receipt/run identifiers are lineage, not metrics. Restore the original tolerance after this check.

## Check two independent CPU fits

The unchanged rerun tests caching, not reproducibility of fitting. In a second clean checkout at the same source commit, use the same Python, CPU dependency versions, manifest, staged train/validation inputs and original tolerance. Use a separate empty DVC cache and local tracking store; do not copy DVC objects or run-cache entries from the first checkout. Follow the install, stage and first-run commands there. Confirm from both first-run logs that `train` actually executed. Then compare the two snapshots, replacing the second path below with the actual local path:

```powershell
& $Python scripts/verify_phase3.py artifacts/phase3-repro/first 'C:\path\to\second\artifacts\phase3-repro\first'
```

The helper hashes both model NPZ files by their bytes and compares the full validation patch and event metrics as JSON values, without rounding. It requires matching manifest, model and preprocessing versions, and matching tolerance in repeat mode. It reports frozen lineage hashes separately; their equality (and equality of full reports, timestamps, absolute paths or MLflow run IDs) is not required. Exit codes: `0` matches the selected check, `1` mismatch, `2` invalid or missing input. The helper does not run stages, open audio or certify that two fits actually occurred; keep the DVC logs and lineage receipts as separate evidence. Exact repeatability here is a same-environment check, not a cross-platform guarantee.

## Verified run

Two clean worktrees at `cb00954a6d44812c1866c067b998b005e9afd3a9` used Windows x64, Python 3.12.14, PyTorch `2.15.0+cpu`, DVC 3.67.1 and MLflow Skinny 3.18.0. The second environment was installed independently from the dependency snapshot. Each worktree staged 76 training and 9 validation recordings; the held-out files were absent. Both cold runs executed all five stages and produced byte-identical weights, frozen candidate metadata and validation reports. The selected classical model reproduced the Phase 2 development event macro F1 of **0.8901** at 50 ms.

| Check | Observed result |
| --- | --- |
| Rerun the same input and config | All five stages were skipped. The local MLflow receipt was unchanged. |
| Change only validation tolerance from 50 to 40 ms | Only `evaluate` and `track` ran. Both model weights, candidate freeze, and validation patch metrics stayed the same. The new event metrics were tracked in a separate run. |
| Restore the original tolerance | DVC restored the cached validation output and the tracker reused the original MLflow run. |

The frozen candidate digest was `51dc654187234816ba8f80deea3ad3fb7f7e1946c00ccd39f2fed7e8087c7f52`; the validation report digest was `8e7512dc192161bcfdbf809227360a62c9ae9ccacd5a9f58c6210f74374495b1`. The two model files also matched the original Phase 2 artifact hashes. The full test suite passed (265 tests), along with Ruff and `pip check`. MLflow emitted a SQLAlchemy deprecation warning during the suite but completed the real runs. No holdout evaluation or model promotion was performed.
