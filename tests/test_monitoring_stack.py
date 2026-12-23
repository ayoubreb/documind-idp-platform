"""Tests de validation syntaxique et structurelle de la stack Monitoring (Prometheus + Grafana) et du Runbook."""

import json
from pathlib import Path

import yaml


def test_prometheus_and_alert_rules_yaml_are_valid() -> None:
    prom_cfg = yaml.safe_load(
        Path("monitoring/prometheus.yml").read_text(encoding="utf-8")
    )
    assert prom_cfg["global"]["scrape_interval"] == "15s"
    jobs = {j["job_name"]: j for j in prom_cfg["scrape_configs"]}
    assert "documind-api-azure" in jobs
    azure_job = jobs["documind-api-azure"]
    assert azure_job["scheme"] == "https"
    assert azure_job["metrics_path"] == "/metrics"
    assert (
        "documind-ai-ayoub-gqb0a3a3dae2dte2.spaincentral-01.azurewebsites.net"
        in azure_job["static_configs"][0]["targets"]
    )

    rules_cfg = yaml.safe_load(
        Path("monitoring/alert_rules.yml").read_text(encoding="utf-8")
    )
    rules = rules_cfg["groups"][0]["rules"]
    assert len(rules) == 3
    durations = {r["alert"]: r["for"] for r in rules}
    assert durations == {
        "DocuMindApiDown": "1m",
        "DocuMindHighLatencyP95": "2m",
        "DocuMindHigh5xxErrorRate": "2m",
    }


def test_monitoring_docker_compose_and_grafana_provisioning() -> None:
    compose = yaml.safe_load(
        Path("monitoring/docker-compose.yml").read_text(encoding="utf-8")
    )
    assert "127.0.0.1:9090:9090" in compose["services"]["prometheus"]["ports"]
    assert "127.0.0.1:3000:3000" in compose["services"]["grafana"]["ports"]

    ds = yaml.safe_load(
        Path("monitoring/grafana/provisioning/datasources/prometheus.yml").read_text(
            encoding="utf-8"
        )
    )
    assert ds["datasources"][0]["url"] == "http://prometheus:9090"

    dash_prov = yaml.safe_load(
        Path("monitoring/grafana/provisioning/dashboards/dashboards.yml").read_text(
            encoding="utf-8"
        )
    )
    assert dash_prov["providers"][0]["options"]["path"] == "/var/lib/grafana/dashboards"

    graf_alerts = yaml.safe_load(
        Path("monitoring/grafana/provisioning/alerting/alerts.yml").read_text(
            encoding="utf-8"
        )
    )
    alert_rules = graf_alerts["groups"][0]["rules"]
    assert len(alert_rules) == 3
    assert [r["for"] for r in alert_rules] == ["1m", "2m", "2m"]


def test_grafana_dashboard_json_has_all_8_required_panels() -> None:
    dash = json.loads(
        Path("monitoring/grafana/dashboards/documind_monitoring.json").read_text(
            encoding="utf-8"
        )
    )
    assert dash["title"] == "DocuMind AI – Production Monitoring"
    panels = dash["panels"]
    assert len(panels) == 8

    panel_types = {p["id"]: p["type"] for p in panels}
    assert panel_types == {
        1: "stat",
        2: "stat",
        3: "timeseries",
        4: "timeseries",
        5: "timeseries",
        6: "gauge",
        7: "piechart",
        8: "timeseries",
    }

    all_exprs = " ".join(p["targets"][0]["expr"] for p in panels)
    assert 'up{job="documind-api-azure"}' in all_exprs
    assert "documind_predictions_total" in all_exprs
    assert "histogram_quantile(0.95" in all_exprs
    assert "sum by (classe) (documind_predictions_total)" in all_exprs
    assert "process_resident_memory_bytes" in all_exprs

    runbook = Path("docs/MLOPS_DEPLOYMENT_RUNBOOK.md").read_text(encoding="utf-8")
    assert "SCM_DO_BUILD_DURING_DEPLOYMENT=true" in runbook
    assert "AZURE_CLIENT_ID" in runbook
    assert "**10**" in runbook
