// Copyright © 2026 Intel Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Right-panel metrics, modelled on the HLS AI Suite UI (ConfigurationMetricsAccordion,
// ResourceUtilizationAccordion + MetricsPoller). Data contract = HLS metrics-collector /metrics.
import {
  CategoryScale, Chart as ChartJS, Filler, Legend, LinearScale, LineElement, PointElement, Tooltip,
} from "chart.js";
import { useEffect, useState } from "react";
import { Line } from "react-chartjs-2";
import { Accordion } from "./Accordion";
import { api, type Json } from "./api";

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Tooltip, Legend, Filler);

export type MetricsState = { system: Json | null; app: Json | null; platform: Json | null; updated: number | null };

/** Polls every `ms` (skips while the tab is hidden), like the HLS MetricsPoller. */
export function useMetrics(ms = 2000, refreshKey = 0): MetricsState {
  const [st, setSt] = useState<MetricsState>({ system: null, app: null, platform: null, updated: null });
  useEffect(() => {
    api.platformInfo().then((platform) => setSt((s) => ({ ...s, platform })), () => undefined);
  }, []);
  useEffect(() => {
    let alive = true;
    const tick = async () => {
      if (document.hidden) return;
      try {
        const [system, app] = await Promise.all([api.metrics(120), api.appMetrics()]);
        if (alive) setSt((s) => ({ ...s, system, app, updated: Date.now() }));
      } catch {
        /* server restarting; keep last snapshot */
      }
    };
    tick();
    const t = window.setInterval(tick, ms);
    return () => {
      alive = false;
      window.clearInterval(t);
    };
  }, [ms, refreshKey]);
  return st;
}

const fmtTs = (ts: string) => {
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? ts : d.toLocaleTimeString([], { hour12: false });
};
const sec = (v: number | null | undefined) => (v == null ? "–" : v < 1 ? `${Math.round(v * 1000)} ms` : `${v.toFixed(2)} s`);

function chartOptions(max: number | undefined, unit: string) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: false as const,
    elements: { point: { radius: 0 }, line: { borderWidth: 2 } },
    interaction: { mode: "index" as const, intersect: false },
    scales: {
      y: { beginAtZero: true, max, title: { display: true, text: unit }, ticks: { font: { size: 10 } } },
      x: { ticks: { maxRotation: 0, autoSkip: true, autoSkipPadding: 24, maxTicksLimit: 4, font: { size: 10 } } },
    },
    plugins: { legend: { display: true, position: "top" as const, labels: { boxWidth: 12, font: { size: 11 } } } },
  };
}

function Chart({ title, series, idx = 1, color, label, max = 100, unit = "Utilization (%)", current }: {
  title: string; series: any[][] | undefined; idx?: number; color: string; label: string;
  max?: number; unit?: string; current?: string;
}) {
  const rows = series ?? [];
  const last = rows.length ? rows[rows.length - 1][idx] : null;
  return (
    <div className="graph-container">
      <h4>
        {title} <span className="graph-now">{current ?? (last == null ? "" : `${Number(last).toFixed(1)}${max === 100 ? "%" : ""}`)}</span>
      </h4>
      <div className="chart">
        {rows.length ? (
          <Line
            data={{
              labels: rows.map((r) => fmtTs(r[0])),
              datasets: [{ label, data: rows.map((r) => r[idx] ?? 0), borderColor: color,
                           backgroundColor: color.replace("rgb", "rgba").replace(")", ", 0.15)"), fill: true, tension: 0.35 }],
            }}
            options={chartOptions(max, unit)}
          />
        ) : (
          <div className="no-data">Waiting for data...</div>
        )}
      </div>
    </div>
  );
}

export function ConfigurationAccordion({ platform }: { platform: Json | null }) {
  const rows: [string, string | undefined][] = [
    ["Processor", platform?.Processor], ["NPU", platform?.NPU], ["iGPU", platform?.iGPU],
    ["Memory", platform?.Memory], ["Storage", platform?.Storage], ["OS", platform?.OS],
    ["OpenVINO", platform?.OpenVINO],
  ];
  return (
    <Accordion title="Configuration">
      <div className="platform-configuration">
        <h4>Platform Configuration</h4>
        {rows.filter(([k, v]) => v || k !== "OpenVINO").map(([k, v]) => (
          <p key={k}><strong>{k}:</strong> {v || (platform ? "N/A" : "Loading...")}</p>
        ))}
      </div>
    </Accordion>
  );
}

export function PerformanceAccordion({ app }: { app: Json | null }) {
  const p = app?.pipelines ?? {};
  const llm = app?.llm ?? {};
  const g = app?.guardrails ?? {};
  const last = app?.last_run;
  return (
    <Accordion title="Pipeline Performance">
      {!app ? (
        <div className="no-data">Waiting for data...</div>
      ) : (
        <div className="perf">
          <div className="tiles">
            <div className="tile"><div className="tile-v">{p.total ?? 0}</div><div className="tile-l">pipelines</div></div>
            <div className="tile"><div className="tile-v">{sec(p.p50_s)}</div><div className="tile-l">p50 latency</div></div>
            <div className="tile"><div className="tile-v">{sec(p.p95_s)}</div><div className="tile-l">p95 latency</div></div>
            <div className="tile"><div className="tile-v">{llm.tokens_per_s ?? "–"}</div><div className="tile-l">LLM tok/s</div></div>
          </div>
          {last?.steps?.length > 0 && (
            <>
              <h4>
                Last run <span className="mono">{last.run_id}</span>
                {last.status && <span className={`badge ${last.status}`}>{last.status}</span>}
                {last.duration_s != null && <span className="muted"> {sec(last.duration_s)}</span>}
              </h4>
              <table className="steps">
                <thead><tr><th>step</th><th>time</th><th title="average CPU cores busy during the step (100% = 1 core)">cores</th><th /></tr></thead>
                <tbody>
                  {last.steps.map((s: Json, i: number) => (
                    <tr key={i}>
                      <td title={s.node}>{s.skill}</td>
                      <td className="num">{sec(s.duration_s)}</td>
                      <td className="num">{s.cpu_percent != null ? (s.cpu_percent / 100).toFixed(1) : "–"}</td>
                      <td><span className={`dot ${s.status}`} title={s.status} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
          <h4>Agents (LLM)</h4>
          {llm.calls ? (
            <table className="steps">
              <thead><tr><th>agent</th><th>calls</th><th>mean</th><th>tok/s</th></tr></thead>
              <tbody>
                {Object.entries(llm.by_agent ?? {}).map(([k, v]: [string, any]) => (
                  <tr key={k}><td>{k.replace("_agent", "")}</td><td className="num">{v.calls}</td>
                    <td className="num">{sec(v.mean_s)}</td><td className="num">{v.tokens_per_s ?? "–"}</td></tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="muted small">No LLM calls yet (rules mode or no requests).</p>
          )}
          <div className="kv">
            <span>Guardrail checks <b>{g.checked ?? 0}</b></span>
            <span>blocked <b>{g.blocked ?? 0}</b></span>
            <span>PHI redacted <b>{g.redacted ?? 0}</b></span>
          </div>
          {Object.keys(app.plan_sources ?? {}).length > 0 && (
            <div className="kv">
              Plans{" "}
              {Object.entries(app.plan_sources).map(([k, v]) => (
                <span key={k} className="chip">{k}: {String(v)}</span>
              ))}
            </div>
          )}
        </div>
      )}
    </Accordion>
  );
}

export function ResourceAccordion({ system, updated }: { system: Json | null; updated: number | null }) {
  const s = system ?? {};
  const proc = s.app_process?.length ? s.app_process[s.app_process.length - 1] : null;
  const freq = s.gpu_frequency_mhz?.length ? s.gpu_frequency_mhz[s.gpu_frequency_mhz.length - 1][1] : null;
  const src = s.source === "hls-metrics-collector" ? "HLS metrics-collector" : "built-in (psutil + sysfs)";
  return (
    <Accordion title="Resource Utilization" extra={system && <span className="badge source" title={s.remote_error ?? ""}>{src}</span>}>
      {updated && <p className="last-updated">Last updated: {new Date(updated).toLocaleTimeString()}</p>}
      {proc && (
        <p className="last-updated">
          Agent process: {proc[1]}% CPU · {Math.round(proc[2])} MB RSS{freq ? ` · GPU ${freq} MHz` : ""}
        </p>
      )}
      <div className="metrics-graphs">
        <Chart title="CPU Utilization" series={s.cpu_utilization} color="rgb(54, 162, 235)" label="CPU %" />
        <Chart title="Memory Utilization" series={s.memory} idx={4} color="rgb(255, 99, 132)" label="Memory %"
          current={s.memory?.length ? `${s.memory.at(-1)[2]} / ${s.memory.at(-1)[1]} GB` : undefined} />
        {(s.gpu_utilization?.length > 0 || s.capabilities?.gpu) && (
          <Chart title="GPU Utilization" series={s.gpu_utilization} color="rgb(75, 192, 192)" label="GPU %" />
        )}
        {(s.npu_utilization?.length > 0 || s.capabilities?.npu) && (
          <Chart title="NPU Utilization" series={s.npu_utilization} color="rgb(153, 102, 255)" label="NPU %" />
        )}
        {s.power?.length > 0 && (
          <Chart title="Package Power" series={s.power} color="rgb(255, 159, 64)" label="Package W" max={undefined} unit="Power (W)"
            current={`${Number(s.power.at(-1)[1]).toFixed(1)} W`} />
        )}
      </div>
    </Accordion>
  );
}
