import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Json, type SseEvent } from "./api";
import { AuditView } from "./Audit";
import { Accordion } from "./Accordion";
import brandSlot from "./assets/BrandSlot.svg";
import { Dag } from "./Dag";
import { GuideModal } from "./Guide";
import { ConfigurationAccordion, PerformanceAccordion, ResourceAccordion, useMetrics } from "./Metrics";
import { ApprovalPrompt, ChannelPrompt, ReviewPrompt } from "./Prompts";
import { Results } from "./Results";

const TITLE = "Health & Life Sciences AI Suite";

type Item =
  | { kind: "user"; text: string }
  | { kind: "assistant"; text: string }
  | { kind: "error"; text: string }
  | { kind: "intent"; data: Json }
  | { kind: "plan"; data: Json; steps: Record<string, Json>; run?: Json }
  | { kind: "input"; req: Json; answered: boolean }
  | { kind: "result"; final: Json; run?: Json };

const EXAMPLES = [
  "count the cells",
  "segment the nuclei and measure their area",
  "classify and measure the cells",
  "what channels does this image have?",
  "run the standard Geti HCI pipeline",
];
const ACCEPT = ".png,.jpg,.jpeg,.tif,.tiff,.zip,.dcm,.dicom,.mp4,.avi";

export default function App() {
  const [health, setHealth] = useState<Json | null>(null);
  const [sid, setSid] = useState("");
  const [image, setImage] = useState<Json | null>(null);
  const [approval, setApproval] = useState(true);
  const [review, setReview] = useState(true);
  const [items, setItems] = useState<Item[]>([]);
  const [busy, setBusy] = useState(false);
  const [text, setText] = useState("");
  const [tab, setTab] = useState<"chat" | "audit" | "skills" | "metrics">("chat");
  const [guide, setGuide] = useState(false);
  const [rightOpen, setRightOpen] = useState(true);
  const [workflows, setWorkflows] = useState<Json[]>([]);
  const [skills, setSkills] = useState<Json[]>([]);
  const [uploading, setUploading] = useState(false);
  const [auditKey, setAuditKey] = useState(0);
  const endRef = useRef<HTMLDivElement>(null);
  const m = useMetrics(2000);

  const push = (it: Item) => setItems((xs) => [...xs, it]);
  const updateLastPlan = (fn: (p: Extract<Item, { kind: "plan" }>) => Extract<Item, { kind: "plan" }>) =>
    setItems((xs) => {
      const i = xs.map((x) => x.kind).lastIndexOf("plan");
      if (i < 0) return xs;
      const copy = xs.slice();
      copy[i] = fn(copy[i] as Extract<Item, { kind: "plan" }>);
      return copy;
    });

  const newSession = useCallback(async () => {
    const s = await api.newSession(approval, review);
    setSid(s.id);
    setImage(null);
    setItems([]);
  }, [approval, review]);

  useEffect(() => {
    api.health().then(setHealth, () => setHealth(null));
    api.skills().then(setSkills, () => undefined);
    api.workflows().then(setWorkflows, () => undefined);
    newSession().catch((e) => push({ kind: "error", text: `Cannot reach the server: ${e.message}` }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [items]);

  const consume = async (events: AsyncGenerator<SseEvent>) => {
    setBusy(true);
    let lastRun: Json | undefined;
    try {
      for await (const { event, data } of events) {
        switch (event) {
          case "intent":
            push({ kind: "intent", data });
            break;
          case "plan":
            push({ kind: "plan", data, steps: {} });
            break;
          case "step":
            updateLastPlan((p) => ({ ...p, steps: { ...p.steps, [data.node_id]: data } }));
            break;
          case "run":
            lastRun = data;
            updateLastPlan((p) => ({ ...p, run: data }));
            break;
          case "input_request":
            push({ kind: "input", req: data, answered: false });
            break;
          case "final":
            if (data.run_id && data.deliverables) push({ kind: "result", final: data, run: lastRun });
            else push({ kind: "assistant", text: data.message || data.status });
            break;
          case "message":
            push({ kind: "assistant", text: data.message });
            break;
          case "error":
            push({ kind: "error", text: data.message });
            break;
        }
      }
    } catch (e: any) {
      push({ kind: "error", text: e.message ?? String(e) });
    } finally {
      setBusy(false);
      setAuditKey((k) => k + 1);
      api.workflows().then(setWorkflows, () => undefined);
    }
  };

  const send = async (msg: string) => {
    const t = msg.trim();
    if (!t || busy || !sid) return;
    setText("");
    push({ kind: "user", text: t });
    await consume(api.send(sid, t));
  };

  const answer = async (idx: number, req: Json, response: Json) => {
    setItems((xs) => xs.map((x, i) => (i === idx && x.kind === "input" ? { ...x, answered: true } : x)));
    await consume(api.resume(sid, req.id, response));
  };

  const onUpload = async (f: File | undefined) => {
    if (!f || !sid) return;
    setUploading(true);
    try {
      const img = await api.upload(sid, f);
      setImage(img);
      push({ kind: "assistant", text: `Loaded ${img.name} (${img.format}).` });
    } catch (e: any) {
      push({ kind: "error", text: `Upload rejected: ${e.message}` });
    } finally {
      setUploading(false);
      setAuditKey((k) => k + 1);
    }
  };

  const toggleApproval = async (v: boolean) => {
    setApproval(v);
    if (sid) await api.setApproval(sid, v).catch(() => undefined);
  };

  const toggleReview = async (v: boolean) => {
    setReview(v);
    if (sid) await api.setReview(sid, v).catch(() => undefined);
  };

  const info = image?.info ?? {};
  return (
    <div className="app">
      <header className="header">
        <img src={brandSlot} alt="Intel" className="brand-logo" width={89} height={72} />
        <div className="header-title">{TITLE}</div>
        <div className="header-app">Microscopy Agent</div>
      </header>

      <div className="top-panel">
        <div className="row">
          <button className="hls-btn" onClick={() => newSession()} disabled={busy}>
            New session
          </button>
          <label className="switch" title="Pause for channel mapping and pipeline approval before running">
            <input type="checkbox" checked={approval} onChange={(e) => toggleApproval(e.target.checked)} />
            <span className="slider" />
            Ask before running a pipeline
          </label>
          <label className="switch" title="After each run, ask whether the results are acceptable; feedback triggers a re-plan">
            <input type="checkbox" checked={review} onChange={(e) => toggleReview(e.target.checked)} />
            <span className="slider" />
            Review results
          </label>
        </div>
        <div className="row">
          {health && (
            <span className={`badge ${health.mode}`} title={JSON.stringify(health.llm)}>
              {health.mode === "llm" ? `LLM · ${health.llm.planner}` : "rules mode"}
            </span>
          )}
          {health && <span className="badge">{health.skills} skills</span>}
          <span className="badge warn">Research use only</span>
          <span className="guide-btn" role="button" tabIndex={0} onClick={() => setGuide(true)}
            onKeyDown={(e) => e.key === "Enter" && setGuide(true)}>
            ⓘ Guide
          </span>
        </div>
      </div>

      <div className={`container ${rightOpen && tab !== "metrics" ? "" : "rp-collapsed"} ${tab === "metrics" ? "rp-hidden" : ""}`}>
      <aside className="left-panel">
        <Accordion title="Image">
          <label className={`drop ${uploading ? "busy" : ""}`}>
            <input type="file" accept={ACCEPT} onChange={(e) => onUpload(e.target.files?.[0])} disabled={uploading || busy} />
            {uploading ? "Uploading…" : "Choose OME-Zarr (.zip), OME-TIFF, TIFF, DICOM, PNG or JPEG"}
          </label>
          {image && (
            <div className="imginfo">
              <div className="mono">{image.name}</div>
              <div>
                {image.format} · {info.width}×{info.height} · {info.channels} ch · {info.dtype}
                {info.levels > 1 ? ` · ${info.levels} levels` : ""}
              </div>
              {info.channel_names?.length > 0 && (
                <div className="chips">
                  {info.channel_names.map((n: string, i: number) => (
                    <span className="chip" key={i}>
                      {i}:{n}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </Accordion>
        <Accordion title="Try">
          {EXAMPLES.map((e) => (
            <button className="link" key={e} onClick={() => send(e)} disabled={busy || !image}>
              {e}
            </button>
          ))}
        </Accordion>
        <Accordion title="Saved workflows">
          {workflows.length === 0 && <div className="muted small">Say “save this workflow as &lt;name&gt;” after a run.</div>}
          {workflows.map((w) => (
            <div className="wf" key={w.name}>
              <button className="link" title={w.steps.join(" → ")} onClick={() => send(`run saved workflow ${w.name}`)} disabled={busy || !image}>
                ▶ {w.name}
              </button>
              <button
                className="icon"
                title="delete"
                onClick={() => api.deleteWorkflow(w.name).then(() => api.workflows().then(setWorkflows))}
              >
                ✕
              </button>
            </div>
          ))}
        </Accordion>
      </aside>

      <main>
        <nav className="tabs">
          {(["chat", "audit", "skills", "metrics"] as const).map((t) => (
            <button key={t} className={tab === t ? "active" : ""} onClick={() => setTab(t)}>
              {t}
            </button>
          ))}
        </nav>

        {tab === "audit" && sid && <AuditView sid={sid} refreshKey={auditKey} />}
        {tab === "metrics" && (
          <div className="dashboard">
            <ResourceAccordion system={m.system} updated={m.updated} />
            <PerformanceAccordion app={m.app} />
            <ConfigurationAccordion platform={m.platform} />
          </div>
        )}
        {tab === "skills" && (
          <div className="skills">
            {skills.map((s) => (
              <div className="card" key={s.name}>
                <div className="card-title">
                  {s.name} {s.status && s.status !== "available" && <span className="badge warn">{s.status}</span>}
                </div>
                <div className="muted">{s.description}</div>
              </div>
            ))}
          </div>
        )}
        {tab === "chat" && (
          <>
            <div className="thread">
              {items.length === 0 && (
                <div className="empty">
                  Upload a microscopy image, then describe the analysis in plain language. The agent plans a pipeline from
                  its skills, asks you about channels and approval, runs it and reports the results.
                </div>
              )}
              {items.map((it, i) => {
                switch (it.kind) {
                  case "user":
                    return <div key={i} className="bubble user">{it.text}</div>;
                  case "assistant":
                    return <div key={i} className="bubble bot">{it.text}</div>;
                  case "error":
                    return <div key={i} className="bubble error">{it.text}</div>;
                  case "intent":
                    return (
                      <div key={i} className="note">
                        intent <b>{it.data.intent.task}</b> · {it.data.note}
                        {it.data.intent.detection_backend ? ` · backend ${it.data.intent.detection_backend}` : ""}
                      </div>
                    );
                  case "plan":
                    return (
                      <div key={i} className="card">
                        <div className="card-title">
                          Plan <span className="badge">{it.data.graph.source}</span>
                          <span className="muted"> · {it.data.graph.nodes.length} steps</span>
                          {it.data.attempts?.length > 1 && <span className="muted"> · {it.data.attempts.length} attempts</span>}
                        </div>
                        <Dag graph={it.data.graph} steps={Object.keys(it.steps).length ? it.steps : undefined} />
                        {it.data.graph.notes?.length > 0 && (
                          <ul className="notes">
                            {it.data.graph.notes.map((n: string, j: number) => <li key={j}>{n}</li>)}
                          </ul>
                        )}
                      </div>
                    );
                  case "input":
                    return it.req.payload.kind === "channel_mapping" ? (
                      <ChannelPrompt key={i} req={it.req} disabled={it.answered || busy} onAnswer={(r) => answer(i, it.req, r)} />
                    ) : it.req.payload.kind === "review" ? (
                      <ReviewPrompt key={i} req={it.req} disabled={it.answered || busy} onAnswer={(r) => answer(i, it.req, r)} />
                    ) : (
                      <ApprovalPrompt key={i} req={it.req} disabled={it.answered || busy} onAnswer={(r) => answer(i, it.req, r)} />
                    );
                  case "result":
                    return <Results key={i} sid={sid} final={it.final} run={it.run} />;
                }
              })}
              {busy && <div className="note pulse">working…</div>}
              <div ref={endRef} />
            </div>
            <form
              className="composer"
              onSubmit={(e) => {
                e.preventDefault();
                send(text);
              }}
            >
              <input
                value={text}
                maxLength={2000}
                onChange={(e) => setText(e.target.value)}
                placeholder={image ? "e.g. classify the cells using channels DAPI, CD20 and CD3" : "Upload an image first"}
                disabled={busy}
              />
              <button type="submit" disabled={busy || !text.trim()}>
                Send
              </button>
            </form>
          </>
        )}
      </main>

      <aside className="right-panel">
        <span className="arrow" role="button" aria-label={rightOpen ? "Collapse panel" : "Expand panel"}
          onClick={() => setRightOpen(!rightOpen)}>
          {rightOpen ? "›" : "‹"}
        </span>
        {rightOpen && (
          <div className="right-scroll">
            <ConfigurationAccordion platform={m.platform} />
            <PerformanceAccordion app={m.app} />
            <ResourceAccordion system={m.system} updated={m.updated} />
          </div>
        )}
      </aside>
      </div>

      <footer className="footer">© {new Date().getFullYear()} Intel Corporation. All rights reserved. · Research use only — not for diagnostic use.</footer>
      {guide && <GuideModal onClose={() => setGuide(false)} />}
    </div>
  );
}
