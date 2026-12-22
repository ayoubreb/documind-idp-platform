"""Validation automatique des résultats JMeter (taux d'erreur et latence P95)."""

from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence


def _resolve_jtl_path(path: Path | str) -> Path:
    """Valide le chemin du fichier JTL contre tout Path Traversal (CWE-22)."""
    raw = Path(path)
    if ".." in raw.parts:
        raise ValueError(f"Chemin JTL refusé ('..' interdit) : {path}")
    resolved = raw.resolve()
    roots = (
        Path.cwd().resolve(),
        Path(__file__).resolve().parent.parent,
        Path(tempfile.gettempdir()).resolve(),
    )
    if not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError(f"Chemin JTL hors des répertoires autorisés : {resolved}")
    return resolved


def _percentile_95(values: Sequence[float]) -> float:
    """Calcule le 95e centile linéaire (équivalent numpy.percentile(..., 95))."""
    sorted_vals = sorted(float(v) for v in values)
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = 0.95 * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    weight = pos - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


def check_jmeter_results(
    jtl_path: str | Path = "results.jtl",
    max_error_rate: Optional[float] = None,
    max_p95_ms: Optional[float] = None,
) -> dict[str, Any]:
    """Analyse un fichier `results.jtl` JMeter et vérifie les seuils SLA."""
    err_threshold = float(
        max_error_rate
        if max_error_rate is not None
        else os.environ.get("MAX_ERROR_RATE", "0.01")
    )
    p95_threshold = float(
        max_p95_ms if max_p95_ms is not None else os.environ.get("MAX_P95_MS", "500")
    )

    safe_jtl = _resolve_jtl_path(jtl_path)
    if not safe_jtl.exists():
        raise FileNotFoundError(f"Fichier JTL introuvable : {safe_jtl}")

    latencies: list[float] = []
    errors = 0

    with safe_jtl.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            elapsed = float(row.get("elapsed", 0.0) or 0.0)
            success_str = str(row.get("success", "")).strip().lower()
            code_str = str(row.get("responseCode", "")).strip()
            latencies.append(elapsed)
            if success_str != "true" or code_str != "200":
                errors += 1

    total = len(latencies)
    if total == 0:
        raise ValueError(
            "Performance validation failed: aucun échantillon dans results.jtl"
        )

    error_rate = errors / total
    p95 = _percentile_95(latencies)

    print(f"Requests: {total}")
    print(f"Error rate: {error_rate:.4f}")
    print(f"P95: {p95:.2f} ms")

    if error_rate > err_threshold or p95 > p95_threshold:
        raise ValueError(
            f"Performance validation failed: error_rate={error_rate:.4f} "
            f"(max={err_threshold:.4f}), p95={p95:.2f}ms (max={p95_threshold:.2f}ms)"
        )

    return {
        "requests": total,
        "errors": errors,
        "error_rate": round(error_rate, 6),
        "p95_ms": round(p95, 2),
        "max_error_rate": err_threshold,
        "max_p95_ms": p95_threshold,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Vérifie les SLA JMeter (error_rate & P95)."
    )
    parser.add_argument(
        "--jtl", default="results.jtl", help="Chemin du fichier results.jtl."
    )
    parser.add_argument("--max-error-rate", type=float, default=None)
    parser.add_argument("--max-p95-ms", type=float, default=None)
    args = parser.parse_args(argv)

    check_jmeter_results(
        jtl_path=args.jtl,
        max_error_rate=args.max_error_rate,
        max_p95_ms=args.max_p95_ms,
    )


if __name__ == "__main__":
    main()
