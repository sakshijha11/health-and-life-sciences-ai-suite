// Copyright © 2026 Intel Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import { useEffect, useState } from "react";
import { api, type Json } from "./api";

function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') (cell += '"'), i++;
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") row.push(cell), (cell = "");
    else if (ch === "\n") row.push(cell), rows.push(row), (row = []), (cell = "");
    else if (ch !== "\r") cell += ch;
  }
  if (cell || row.length) row.push(cell), rows.push(row);
  return rows;
}

function CsvPreview({ url }: { url: string }) {
  const [rows, setRows] = useState<string[][] | null>(null);
  useEffect(() => {
    fetch(url)
      .then((r) => (r.ok ? r.text() : Promise.reject(r.statusText)))
      .then((t) => setRows(parseCsv(t)))
      .catch(() => setRows([]));
  }, [url]);
  if (!rows) return <div className="muted">loading table…</div>;
  if (rows.length < 2) return <div className="muted">empty table</div>;
  const [head, ...body] = rows;
  return (
    <div className="table-wrap">
      <div className="muted">
        {body.length} rows{body.length > 15 ? " (first 15 shown)" : ""}
      </div>
      <table>
        <thead>
          <tr>{head.map((h, i) => <th key={i}>{h}</th>)}</tr>
        </thead>
        <tbody>
          {body.slice(0, 15).map((r, i) => (
            <tr key={i}>{r.map((c, j) => <td key={j}>{c}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Results({ sid, final, run }: { sid: string; final: Json; run?: Json }) {
  const files: Record<string, string> = final.files ?? {};
  const deliv: Json[] = Object.values(final.deliverables ?? {});
  const url = (rel: string) => api.fileUrl(sid, final.run_id, rel);
  const pngs = Object.entries(files).filter(([, r]) => r.endsWith(".png"));
  const csvs = Object.entries(files).filter(([, r]) => r.endsWith(".csv"));

  return (
    <div className="card result">
      <div className="card-title">
        Result <span className={`badge ${final.status}`}>{final.status}</span>
        {run?.duration_s !== undefined && <span className="muted"> · {run.duration_s.toFixed(1)} s</span>}
      </div>
      {deliv.map((d, i) => (
        <div className="kpis" key={i}>
          {d.count !== undefined && <Kpi label="objects" value={d.count} />}
          {d.model && <Kpi label="model" value={d.model} />}
          {d.median_area_px != null && <Kpi label="median area px" value={d.median_area_px} />}
          {d.per_class &&
            Object.entries(d.per_class as Record<string, number>).map(([k, v]) => <Kpi key={k} label={k} value={v} />)}
          {d.calcium && (
            <>
              <Kpi label="events" value={d.calcium.events_total} />
              <Kpi label="frames" value={d.calcium.frames} />
              {d.calcium.median_rate_hz != null && <Kpi label="median rate Hz" value={d.calcium.median_rate_hz} />}
              <Kpi label="synchrony" value={`${Math.round(d.calcium.synchrony * 100)}%`} />
            </>
          )}
          {d.type === "InspectionReport" && (
            <>
              <Kpi label="size" value={`${d.shape?.[2]}×${d.shape?.[1]}`} />
              <Kpi label="channels" value={d.channels} />
              <Kpi label="dtype" value={d.dtype} />
              {d.physical_size_um && <Kpi label="pixel µm" value={Number(d.physical_size_um[0]).toPrecision(3)} />}
              {d.instrument?.modality && <Kpi label="DICOM modality" value={d.instrument.modality} />}
              {d.instrument?.manufacturer && (
                <Kpi label="scanner" value={`${d.instrument.manufacturer} ${d.instrument.model ?? ""}`.trim()} />
              )}
              {d.instrument?.phi_tags_present && <Kpi label="not de-identified" value={d.instrument.phi_tags_present.length + " tag(s)"} />}
            </>
          )}
        </div>
      ))}
      {deliv.map((d, i) => (
        <Quality key={`q${i}`} d={d} />
      ))}
      <div className="narrative">{final.message}</div>
      {pngs.map(([k, r]) => (
        <a key={k} href={url(r)} target="_blank" rel="noreferrer">
          <img className="overlay" src={url(r)} alt={k} />
        </a>
      ))}
      {csvs.map(([k, r]) => (
        <CsvPreview key={k} url={url(r)} />
      ))}
      <div className="row files">
        {Object.entries(files).map(([k, r]) => (
          <a key={k} href={url(r)} download>
            ⬇ {r.split("/").pop()}
          </a>
        ))}
      </div>
    </div>
  );
}

function Quality({ d }: { d: Json }) {
  const checks: Json[] = (d.quality?.checks ?? []).filter((c: Json) => c.code !== "interim_models" && c.code !== "rgb_input");
  const defs: Record<string, string> = d.classification?.definitions ?? {};
  const counts = (o?: Record<string, number>) => Object.entries(o ?? {}).map(([k, v]) => `${k} ${v}`).join(" · ");
  if (!checks.length && !Object.keys(defs).length) return null;
  return (
    <div className="quality">
      {checks.map((c) => (
        <div key={c.code} className={`qc qc-${c.level}`}>
          <b>{c.level === "poor" ? "Not reliable" : c.level === "warn" ? "Check" : "Note"}:</b> {c.message}
        </div>
      ))}
      {Object.keys(defs).length > 0 && (
        <details className="defs">
          <summary>
            How the classes were assigned ({d.classification?.mode === "markers" ? "marker positivity" : "shape rules"})
          </summary>
          <ul>
            {Object.entries(defs).map(([k, v]) => (
              <li key={k}>
                <b>{k}</b>: {v}
              </li>
            ))}
          </ul>
          {d.per_marker && <div className="muted">Marker-positive: {counts(d.per_marker)}</div>}
          {d.per_attribute && <div className="muted">States: {counts(d.per_attribute)}</div>}
        </details>
      )}
    </div>
  );
}

function Kpi({ label, value }: { label: string; value: unknown }) {
  return (
    <div className="kpi">
      <div className="kpi-v">{String(value)}</div>
      <div className="kpi-l">{label}</div>
    </div>
  );
}
