import type { Json } from "./api";

// Layered DAG view: column = topological level, so parallel steps stack vertically.
export function Dag({ graph, steps }: { graph: Json; steps?: Record<string, Json> }) {
  const nodes: Json[] = graph.nodes ?? [];
  const deps: Record<string, string[]> = {};
  for (const e of graph.edges ?? []) (deps[e.to] ??= []).push(e.from);
  const level: Record<string, number> = {};
  const lv = (id: string, seen = new Set<string>()): number => {
    if (id === "input" || seen.has(id)) return -1;
    if (level[id] !== undefined) return level[id];
    seen.add(id);
    return (level[id] = 1 + Math.max(-1, ...(deps[id] ?? []).map((d) => lv(d, seen))));
  };
  nodes.forEach((n) => lv(n.id));
  const cols: Json[][] = [];
  nodes.forEach((n) => (cols[level[n.id]] ??= []).push(n));

  return (
    <div className="dag">
      <div className="dag-col">
        <div className="dag-node input">image</div>
      </div>
      {cols.map((col, i) => (
        <div className="dag-col" key={i}>
          <div className="dag-arrow">→</div>
          <div className="dag-stack">
            {col.map((n) => {
              const s = steps?.[n.id];
              const status = s?.status ?? (steps ? "pending" : "planned");
              const params = Object.keys(n.params ?? {}).length ? JSON.stringify(n.params) : "";
              const gst: Json[] = s?.engine_trace ?? [];  // pipelines generated when the step ran on DL Streamer
              const pipelines = gst.flatMap((e) => (e.traces ?? []).map((t: Json) => `${t.pipeline}  [${t.frames} frame(s), ${t.ms} ms]`));
              return (
                <div className={`dag-node ${status}`} key={n.id} title={pipelines.length ? `${gst[0].engine}\n\n${pipelines.join("\n\n")}` : params || n.skill}>
                  <div className="dag-skill">{n.skill}</div>
                  <div className="dag-meta">
                    {status}
                    {s?.duration_s ? ` · ${s.duration_s.toFixed(2)}s` : ""}
                    {s?.executed_skill && s.executed_skill !== n.skill ? ` · via ${s.executed_skill}` : ""}
                    {pipelines.length ? " · DL Streamer" : ""}
                  </div>
                  {params && <div className="dag-params">{params.length > 60 ? params.slice(0, 57) + "…" : params}</div>}
                </div>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );
}
