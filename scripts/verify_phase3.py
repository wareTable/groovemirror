"""Compare local Phase 3 development snapshots without running the pipeline."""

import argparse
import hashlib
import json
import math
from pathlib import Path

WEIGHTS = ('classical.npz', 'cnn.npz')
CONTEXT = ('manifest_sha256', 'preprocessing_version', 'model_version')


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('non-finite number in validation report')
    if isinstance(value, dict):
        for child in value.values():
            _finite(child)
    elif isinstance(value, list):
        for child in value:
            _finite(child)


def _snapshot(root):
    path = root / 'validation.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(report, dict) or type(report.get('schema_version')) is not int
            or report['schema_version'] != 1 or report.get('split') != 'val'):
        raise ValueError(f'{path}: expected a Phase 3 schema v1 val report')
    _finite(report)
    for field in (*CONTEXT, 'frozen_sha256'):
        if not isinstance(report.get(field), str) or not report[field]:
            raise ValueError(f'{path}: missing or invalid {field}')
    for field in ('patch_metrics', 'event_metrics'):
        if not isinstance(report.get(field), dict) or not report[field]:
            raise ValueError(f'{path}: missing or invalid {field}')
    tolerance = report.get('tolerance_seconds')
    if type(tolerance) not in (int, float) or tolerance < 0:
        raise ValueError(f'{path}: missing or invalid tolerance_seconds')
    hashes = {}
    for name in WEIGHTS:
        with (root / 'candidate' / name).open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return report, hashes


def compare(left, right, *, tolerance_change=False):
    """Compare weights and metrics; keep frozen lineage separate from scores."""
    first, first_hashes = _snapshot(left)
    second, second_hashes = _snapshot(right)
    fields = (*CONTEXT, 'tolerance_seconds', 'patch_metrics', 'event_metrics')
    equal = {field: first[field] == second[field] for field in fields}
    weights_match = first_hashes == second_hashes
    if tolerance_change:
        passed = (weights_match and all(equal[field] for field in (*CONTEXT, 'patch_metrics'))
                  and not equal['tolerance_seconds'])
    else:
        passed = weights_match and all(equal.values())
    return {
        'passed': passed,
        'mode': 'tolerance-change' if tolerance_change else 'repeat',
        'weights_sha256': {'left': first_hashes, 'right': second_hashes},
        'weights_equal': weights_match,
        'fields_equal': equal,
        'frozen_sha256': {'left': first['frozen_sha256'], 'right': second['frozen_sha256']},
        'tolerance_seconds': {'left': first['tolerance_seconds'], 'right': second['tolerance_seconds']},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path, help='First phase3-pipeline snapshot directory')
    parser.add_argument('right', type=Path, help='Second phase3-pipeline snapshot directory')
    parser.add_argument('--tolerance-change', action='store_true',
                        help='Expect different tolerances and allow event metrics to differ')
    args = parser.parse_args(argv)
    try:
        result = compare(args.left, args.right, tolerance_change=args.tolerance_change)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
