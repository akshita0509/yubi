"""Keeps benchmarks/bench.py from rotting: runs it small, checks it is deterministic and sound."""
import importlib.util
import json
import pathlib

import pytest

PATH = pathlib.Path(__file__).parent.parent / "benchmarks" / "bench.py"
spec = importlib.util.spec_from_file_location("bench", PATH)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_dataset_is_reproducible_and_seed_sensitive():
    a, b, c = bench.make_sheets(80, 7), bench.make_sheets(80, 7), bench.make_sheets(80, 8)
    assert a == b and a != c
    assert all(s["settlement"] == "2026-12-07" and s["issue"] < s["settlement"] < s["maturity"] for s in a)


def test_every_generated_term_sheet_is_valid_for_the_engine():
    from bondengine.api import TermSheet
    for s in bench.make_sheets(200, 3):
        TermSheet.model_validate(s)


def test_bench_runs_end_to_end_and_reports_agreement(capsys, tmp_path):
    out = tmp_path / "r.json"
    assert bench.main(["--n", "150", "--repeats", "2", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    for needle in ("Bond engine benchmark", "CPU", "NumPy", "seed 12345", "Solver iterations", "bonds/s",
                   "Kernel latency vs batch size"):
        assert needle in text
    r = json.loads(out.read_text())
    assert r["agreement"]["max_rel_diff_dirty"] < 1e-12
    assert r["agreement"]["max_abs_diff_ytm_vs_scalar"] < 1e-10
    assert r["solver"]["batch_newton_iters"]["max"] <= 10
    assert r["dataset"]["n"] == 150 and r["env"]["numpy"]


def test_bench_rejects_bad_arguments():
    with pytest.raises(SystemExit):
        bench.main(["--n", "3"])
