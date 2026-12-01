// Copyright © 2026 Intel Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import { useEffect, useState } from "react";
import { api, type Json } from "./api";

const HIDDEN = new Set(["ts", "kind", "session"]);
const time = (ts: unknown) => (typeof ts === "number" ? new Date(ts * 1000).toLocaleTimeString() : "");

export function AuditView({ sid, refreshKey }: { sid: string; refreshKey: number }) {
  const [rows, setRows] = useState<Json[]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    api.audit(sid).then(setRows, (e) => setError(String(e.message ?? e)));
  }, [sid, refreshKey]);
  if (error) return <div className="error">{error}</div>;
  return (
    <div className="audit">
      <div className="muted">{rows.length} audit entries · append-only JSONL per session</div>
      <table>
        <thead>
          <tr>
            <th>time</th>
            <th>kind</th>
            <th>details</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => {
            const rest = Object.fromEntries(Object.entries(r).filter(([k]) => !HIDDEN.has(k)));
            const s = JSON.stringify(rest);
            return (
              <tr key={i}>
                <td className="nowrap">{time(r.ts)}</td>
                <td className={`nowrap kind-${r.kind}`}>{r.kind}</td>
                <td className="mono" title={s}>
                  {s.length > 220 ? s.slice(0, 217) + "…" : s}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
