import json
from pathlib import Path

from valencity.evals.pii import check_thresholds, evaluate, generate_benchmark, main
from valencity.pii import PIIDetector

THRESHOLDS = Path(__file__).resolve().parent.parent / "evals" / "pii_thresholds.json"


def test_benchmark_is_reproducible():
    a = generate_benchmark(50, seed=3)
    b = generate_benchmark(50, seed=3)
    assert [s.text for s in a] == [s.text for s in b]
    for s in a:
        for _, start, end in s.spans:
            assert 0 <= start < end <= len(s.text)


def test_detector_meets_ci_thresholds():
    scores = evaluate(PIIDetector(), generate_benchmark())
    assert check_thresholds(scores, json.loads(THRESHOLDS.read_text())) == []


def test_checksums_improve_precision():
    samples = generate_benchmark(200, seed=11)
    with_checks = evaluate(PIIDetector(), samples)
    regex_only = evaluate(PIIDetector(validate=False, resolve_overlaps=False), samples)
    tp = sum(s.tp for s in with_checks.values())
    fp_with = sum(s.fp for s in with_checks.values())
    fp_without = sum(s.fp for s in regex_only.values())
    assert fp_with < fp_without and tp > 0


def test_cli_fails_on_impossible_threshold(tmp_path):
    t = tmp_path / "t.json"
    t.write_text(json.dumps({"min_precision": {"phone": 1.01}}))
    assert main(["--n", "30", "--thresholds", str(t)]) == 1
    assert main(["--n", "30"]) == 0
