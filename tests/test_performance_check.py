"""Tests unitaires pour le plan JMeter `performance/test.jmx` et `performance/check_results.py`."""

import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from performance.check_results import check_jmeter_results


def _write_jtl(
    path: Path,
    rows: list[tuple[int, str, str]],
) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timeStamp", "elapsed", "label", "responseCode", "success"])
        for idx, (elapsed, code, ok) in enumerate(rows):
            writer.writerow(
                [1700000000000 + idx * 10, elapsed, "POST /classify", code, ok]
            )
    return path


def test_jmeter_plan_xml_is_valid_and_matches_spec() -> None:
    jmx_path = Path("performance/test.jmx")
    assert jmx_path.exists()
    tree = ET.parse(jmx_path)
    root = tree.getroot()
    assert root.tag == "jmeterTestPlan"
    assert root.attrib.get("jmeter") == "5.6.3"

    props = {
        el.attrib.get("name"): (el.text or "")
        for el in root.iter()
        if "name" in el.attrib
    }
    assert props["ThreadGroup.num_threads"] == "20"
    assert props["ThreadGroup.ramp_time"] == "5"
    assert props["LoopController.loops"] == "10"
    assert props["HTTPSampler.path"] == "/api/v1/predict/classify"
    assert props["HTTPSampler.method"] == "POST"
    assert "FACTURE" in props["Argument.value"]


def test_check_jmeter_results_passes_within_sla(tmp_path: Path) -> None:
    jtl = _write_jtl(
        tmp_path / "ok.jtl",
        [(45 + (i % 40), "200", "true") for i in range(200)],
    )
    summary = check_jmeter_results(jtl)
    assert summary["requests"] == 200
    assert summary["error_rate"] == 0.0
    assert summary["p95_ms"] <= 500.0


def test_check_jmeter_results_fails_when_p95_exceeds_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_P95_MS", "500")
    rows = [(80, "200", "true") for _ in range(90)] + [
        (650, "200", "true") for _ in range(10)
    ]
    jtl = _write_jtl(tmp_path / "slow.jtl", rows)

    with pytest.raises(ValueError, match="Performance validation failed"):
        check_jmeter_results(jtl)


def test_check_jmeter_results_fails_when_error_rate_exceeds_1pct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_ERROR_RATE", "0.01")
    rows = [(55, "200", "true") for _ in range(97)] + [
        (60, "500", "false") for _ in range(3)
    ]
    jtl = _write_jtl(tmp_path / "errors.jtl", rows)

    with pytest.raises(ValueError, match="Performance validation failed"):
        check_jmeter_results(jtl)
