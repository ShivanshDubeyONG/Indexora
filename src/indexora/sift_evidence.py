"""Precomputed SIFT benchmark evidence for the API, read from the checked-in results/ files.

Every table row keeps the CSV's own columns, parsed as the API always did, and gains the same
canonical fields in all three tables. The names follow RunMetrics' aliases in benchmark.py:

    label                            index name and its parameters, unique within a table
    recall_at_k                      fraction from 0 to 1             (CSV recall_at_k)
    median_latency_ms                per-query p50, milliseconds      (CSV per_query_p50_ms)
    p95_latency_ms                   per-query p95, milliseconds      (CSV per_query_p95_ms)
    qps                              batch throughput, queries/second (CSV batch_qps)
    distance_computations_per_query  mean per query                   (CSV distance_computations)
    index_mem_mib                    logical index size, MiB          (CSV index_mem_mib)
    memory_kb                        the same size in KiB, the unit the sweep endpoint uses
    bytes_per_vector                 index bytes per stored vector    (CSV bytes_per_vec)
    build_time_sec                   seconds                          (CSV build_time_sec)

A canonical value is a finite number or None. None means the CSV has no usable value
("-", empty, a missing column or text that is not a number). A real 0 stays 0.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Optional

TABLES = {
    "sift100k_baseline": "sift100k_p66",
    "sift100k_ivfpq": "sift100k_ivfpq",
    "sift10k_hnsw": "sift10k_hnsw",
}
PARAMS = ("nlist", "nprobe", "M", "k_sub", "ef_construction", "ef_search")
METRICS = {
    "recall_at_k": "recall_at_k",
    "median_latency_ms": "per_query_p50_ms",
    "p95_latency_ms": "per_query_p95_ms",
    "qps": "batch_qps",
    "distance_computations_per_query": "distance_computations",
    "index_mem_mib": "index_mem_mib",
    "bytes_per_vector": "bytes_per_vec",
    "build_time_sec": "build_time_sec",
}
_REPO_RESULTS = Path(__file__).resolve().parent.parent.parent / "results"


def results_dir() -> Path:
    """INDEXORA_RESULTS_DIR if set; else ./results as before; else the repository's results/."""
    configured = os.environ.get("INDEXORA_RESULTS_DIR")
    if configured:
        return Path(configured)
    here = Path("results")
    return here if here.is_dir() else _REPO_RESULTS


def number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        n = float(str(value).strip())
    except ValueError:
        return None
    return n if math.isfinite(n) else None


def _legacy_value(text: Optional[str]) -> Any:
    # how the endpoint has always parsed CSV cells; kept so existing raw keys do not change
    if text is None:
        return None
    text = text.strip()
    try:
        return float(text) if "." in text else int(text)
    except ValueError:
        return text


def _label(row: dict[str, Any]) -> str:
    name = str(row.get("index_name") or "Unavailable")
    params = [f"{p}={int(n) if n.is_integer() else n}" for p in PARAMS if (n := number(row.get(p))) is not None]
    return f"{name} ({', '.join(params)})" if params else name


def canonical(row: dict[str, Any]) -> dict[str, Any]:
    """The CSV columns plus the canonical fields described above."""
    out = dict(row)
    out.update({field: number(row.get(column)) for field, column in METRICS.items()})
    out["memory_kb"] = out["index_mem_mib"] * 1024 if out["index_mem_mib"] is not None else None
    out["label"] = _label(row)
    return out


def read_table(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return [canonical({k: _legacy_value(v) for k, v in row.items()}) for row in csv.DictReader(f)]


def _json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def _count(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def provenance_and_dataset(results: Path) -> tuple[dict[str, Optional[str]], Optional[dict[str, Optional[int]]]]:
    """Where the SIFT-100K baseline run came from, as recorded in its benchmark_results.json."""
    data = _json(results / TABLES["sift100k_baseline"] / "benchmark_results.json")
    env, meta, config = (data.get(k) if isinstance(data.get(k), dict) else {} for k in ("environment", "dataset_metadata", "config"))
    provenance = {
        "platform": _text(env.get("platform")),
        "cpu": _text(env.get("processor")),
        "python": _text(env.get("python_version")),
        "numpy": _text(env.get("numpy_version")),
        "git_commit": _text(env.get("git_commit")),
        "dataset_sift100k_sha256": _text(meta.get("base_sha256")),
        "queries_sift100k_sha256": _text(meta.get("query_sha256")),
    }
    dataset = {
        "n_base": _count(meta.get("n_base")),
        "n_queries": _count(meta.get("n_queries")),
        "d": _count(meta.get("d")),
        "k": _count(config.get("k")),
    } if meta else None
    return provenance, dataset


def load_sift_evidence(results: Optional[Path] = None) -> dict[str, Any]:
    results = results or results_dir()
    provenance, dataset = provenance_and_dataset(results)
    evidence: dict[str, Any] = {"provenance": provenance, "dataset_sift100k": dataset}
    for key, folder in TABLES.items():
        evidence[key] = read_table(results / folder / "benchmark_summary.csv")
    return evidence
