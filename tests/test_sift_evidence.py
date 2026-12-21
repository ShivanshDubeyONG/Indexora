"""SIFT benchmark evidence: the checked-in CSVs through /api/benchmark/sift, with one typed row shape."""

import csv
from pathlib import Path

import pytest

from indexora.sift_evidence import METRICS, load_sift_evidence, number

RESULTS = Path(__file__).resolve().parent.parent / "results"
CANONICAL = [*METRICS, "memory_kb", "label"]


def csv_rows(folder: str) -> list[dict[str, str]]:
    with open(RESULTS / folder / "benchmark_summary.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_number_keeps_zero_and_rejects_placeholders() -> None:
    assert number("0") == 0.0 and number("0.0") == 0.0 and number(0) == 0.0
    for bad in ("-", "", " ", "abc", "nan", "inf", None, True):
        assert number(bad) is None


@pytest.mark.parametrize("table,folder", [
    ("sift100k_baseline", "sift100k_p66"), ("sift100k_ivfpq", "sift100k_ivfpq"), ("sift10k_hnsw", "sift10k_hnsw"),
])
def test_every_checked_in_row_has_the_canonical_fields(table: str, folder: str) -> None:
    rows = load_sift_evidence(RESULTS)[table]
    source = csv_rows(folder)
    assert len(rows) == len(source) > 0
    for row, src in zip(rows, source):
        assert all(key in row for key in CANONICAL)
        assert row["median_latency_ms"] == float(src["per_query_p50_ms"])
        assert row["p95_latency_ms"] == float(src["per_query_p95_ms"])
        assert row["qps"] == float(src["batch_qps"])
        assert row["recall_at_k"] == float(src["recall_at_k"])
        assert row["distance_computations_per_query"] == float(src["distance_computations"])
        assert row["index_mem_mib"] == float(src["index_mem_mib"])
        assert row["memory_kb"] == pytest.approx(float(src["index_mem_mib"]) * 1024)
        assert row["per_query_p50_ms"] == float(src["per_query_p50_ms"])  # the CSV's own column is still there
    assert len({r["label"] for r in rows}) == len(rows)


def test_baseline_labels_and_provenance_come_from_the_files() -> None:
    evidence = load_sift_evidence(RESULTS)
    first = evidence["sift100k_baseline"][0]
    assert first["label"] == "exact_reference" and first["nlist"] == "-"
    assert evidence["sift100k_baseline"][2]["label"] == "ivf_flat (nlist=10, nprobe=1)"
    assert evidence["sift100k_ivfpq"][0]["label"] == "ivf_pq (nlist=100, nprobe=1, M=16, k_sub=256)"
    assert evidence["provenance"]["git_commit"].startswith("c84a3dc")
    assert evidence["provenance"]["dataset_sift100k_sha256"].startswith("21f66e29")
    assert evidence["dataset_sift100k"] == {"n_base": 100000, "n_queries": 1000, "d": 128, "k": 10}


def write_results(root: Path) -> Path:
    """A results folder with one missing metric ("-") and one real zero, in the checked-in CSV format."""
    folder = root / "sift100k_p66"
    folder.mkdir(parents=True)
    header = (RESULTS / "sift100k_p66" / "benchmark_summary.csv").read_text(encoding="utf-8").splitlines()[0]
    columns = header.split(",")
    values = dict.fromkeys(columns, "-")
    values.update(index_name="exact_blas", per_query_p50_ms="-", per_query_p95_ms="0.000", batch_qps="0.0",
                  recall_at_k="1.0000", distance_computations="0.0", index_mem_mib="49.59")
    (folder / "benchmark_summary.csv").write_text(header + "\n" + ",".join(values[c] for c in columns) + "\n", encoding="utf-8")
    return root


def test_missing_metric_is_none_and_zero_stays_zero(tmp_path: Path) -> None:
    evidence = load_sift_evidence(write_results(tmp_path))
    [row] = evidence["sift100k_baseline"]
    assert row["median_latency_ms"] is None and row["per_query_p50_ms"] == "-"
    assert row["p95_latency_ms"] == 0.0 and row["qps"] == 0.0 and row["distance_computations_per_query"] == 0.0
    assert evidence["sift100k_ivfpq"] == [] and evidence["sift10k_hnsw"] == []
    assert evidence["dataset_sift100k"] is None
    assert set(evidence["provenance"].values()) == {None}


def test_endpoint_serves_the_typed_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from indexora.api import app

    client = TestClient(app)
    real = client.get("/api/benchmark/sift").json()
    assert real["sift100k_baseline"][0]["median_latency_ms"] == 150.685

    monkeypatch.setenv("INDEXORA_RESULTS_DIR", str(write_results(tmp_path)))
    [row] = client.get("/api/benchmark/sift").json()["sift100k_baseline"]
    assert row["median_latency_ms"] is None and row["qps"] == 0.0
