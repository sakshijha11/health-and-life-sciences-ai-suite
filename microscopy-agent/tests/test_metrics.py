# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Metrics: HLS metrics-collector contract, built-in sampler, app KPIs."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from microscopy_agent import metrics
from microscopy_agent.server import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_builtin_sampler_matches_hls_shape():
    c = metrics.SystemCollector(interval_s=0.25)
    c._prev = c._counters()
    c.sample()
    c.sample()
    p = c.payload(10)
    c.stop()
    for key in ("cpu_utilization", "gpu_utilization", "memory", "power", "npu_utilization"):
        assert isinstance(p[key], list)
    ts, total, used, free, pct = p["memory"][-1]
    assert total > 0 and 0 <= pct <= 100 and used + free == pytest.approx(total, abs=0.05)
    assert 0 <= p["cpu_utilization"][-1][1] <= 100
    for key in ("gpu_utilization", "npu_utilization"):
        assert all(0 <= v <= 100 for _, v in p[key])


def test_app_metrics_from_audit_records():
    m = metrics.AppMetrics()
    for i, d in enumerate((1.0, 2.0, 3.0, 4.0)):
        m.observe({"kind": "step", "run_id": f"r{i}", "node": "seg", "skill": "segment_nuclei",
                   "status": "ok", "duration_s": d / 2, "cpu_percent": 50})
        m.observe({"kind": "pipeline_end", "status": "ok", "duration_s": d})
    m.observe({"kind": "llm_call", "agent": "planner_agent", "duration_s": 2.0, "prompt_tokens": 100,
               "completion_tokens": 40, "error": None})
    m.observe({"kind": "guardrail", "allowed": False, "findings": [{"layer": "L1", "action": "block"}]})
    m.observe({"kind": "guardrail", "allowed": True, "findings": [{"layer": "L1", "action": "redact"}]})
    m.observe({"kind": "plan", "plan": {"source": "llm"}})
    s = m.snapshot()
    assert s["pipelines"]["total"] == 4 and s["pipelines"]["p50_s"] == 2.5
    assert s["last_run"]["run_id"] == "r3" and len(s["last_run"]["steps"]) == 1
    assert s["skills"]["segment_nuclei"] == {"count": 4, "failed": 0, "mean_s": 1.25}
    assert s["llm"]["tokens_per_s"] == 20.0 and s["llm"]["by_agent"]["planner_agent"]["calls"] == 1
    assert s["guardrails"] == {"checked": 2, "blocked": 1, "redacted": 1, "by_layer": {"L1": 2}}
    assert s["plan_sources"] == {"llm": 1}


def test_metrics_endpoints(client):
    m = client.get("/api/metrics?points=5").json()
    assert m["source"] == "builtin" and "cpu_utilization" in m and "capabilities" in m
    info = client.get("/api/platform-info").json()
    for key in ("Processor", "NPU", "iGPU", "Memory", "Storage", "OS"):
        assert key in info
    a = client.get("/api/metrics/app").json()
    assert {"pipelines", "llm", "guardrails", "skills", "uptime_s"} <= set(a)


class _FakeHls(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        body = {"/metrics": {"cpu_utilization": [["t", 1.0]] * 300, "gpu_utilization": [], "memory": [],
                             "power": [["t", 9.5]], "npu_utilization": []},
                "/platform-info": {"Processor": "Fake CPU", "NPU": "Fake NPU", "iGPU": "Fake GPU",
                                   "Memory": "1 GB", "Storage": "1 TB"}}.get(self.path)
        self.send_response(200 if body else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body or {}).encode())

    def log_message(self, *_):
        pass


def test_proxies_hls_collector_and_falls_back():
    srv = HTTPServer(("127.0.0.1", 0), _FakeHls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    object.__setattr__(metrics.SETTINGS, "metrics_url", f"http://127.0.0.1:{srv.server_port}")  # frozen dataclass
    try:
        m = metrics.system_metrics(50)
        assert m["source"] == "hls-metrics-collector" and len(m["cpu_utilization"]) == 50
        assert m["power"] == [["t", 9.5]]
        assert metrics.platform_info()["Processor"] == "Fake CPU"
        srv.shutdown()
        srv.server_close()
        m = metrics.system_metrics(5)  # collector gone -> built-in fallback
        assert m["source"] == "builtin" and "remote_error" in m
    finally:
        object.__setattr__(metrics.SETTINGS, "metrics_url", "")
