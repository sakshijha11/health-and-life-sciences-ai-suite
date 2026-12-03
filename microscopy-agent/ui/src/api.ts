// Thin typed client for server.py. Chat endpoints are POST + Server-Sent Events,
// which EventSource cannot do, so the SSE stream is parsed from fetch().

export type Json = Record<string, any>;
export type SseEvent = { event: string; data: Json };

async function call<T = Json>(method: string, url: string, body?: unknown): Promise<T> {
  const r = await fetch(url, {
    method,
    headers: body === undefined || body instanceof FormData ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : body instanceof FormData ? body : JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await errorText(r));
  return r.json() as Promise<T>;
}

async function errorText(r: Response): Promise<string> {
  try {
    const j = await r.json();
    const d = j.detail;
    if (typeof d === "string") return d;
    if (d?.errors) return d.errors.join("; ");
    return JSON.stringify(d).slice(0, 300);
  } catch {
    return `${r.status} ${r.statusText}`;
  }
}

export async function* stream(url: string, body: unknown): AsyncGenerator<SseEvent> {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
  });
  if (!r.ok || !r.body) throw new Error(await errorText(r));
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let m: RegExpExecArray | null;
    while ((m = /\r?\n\r?\n/.exec(buf))) {
      const block = buf.slice(0, m.index);
      buf = buf.slice(m.index + m[0].length);
      let event = "message";
      let data = "";
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trimStart();
      }
      if (data) yield { event, data: JSON.parse(data) };
    }
  }
}

export const api = {
  health: () => call("GET", "/api/health"),
  skills: () => call<Json[]>("GET", "/api/skills"),
  newSession: (require_approval: boolean, review_results = true) =>
    call("POST", "/api/sessions", { require_approval, review_results }),
  setApproval: (sid: string, require_approval: boolean) => call("PATCH", `/api/sessions/${sid}`, { require_approval }),
  setReview: (sid: string, review_results: boolean) => call("PATCH", `/api/sessions/${sid}`, { review_results }),
  upload: (sid: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return call("POST", `/api/sessions/${sid}/upload`, fd);
  },
  send: (sid: string, text: string) => stream(`/api/sessions/${sid}/messages`, { text }),
  resume: (sid: string, interrupt_id: string, response: Json) =>
    stream(`/api/sessions/${sid}/resume`, { interrupt_id, response }),
  audit: (sid: string) => call<Json[]>("GET", `/api/sessions/${sid}/audit?limit=1000`),
  workflows: () => call<Json[]>("GET", "/api/workflows"),
  deleteWorkflow: (name: string) => call("DELETE", `/api/workflows/${encodeURIComponent(name)}`),
  metrics: (points = 120) => call("GET", `/api/metrics?points=${points}`),
  platformInfo: () => call("GET", "/api/platform-info"),
  appMetrics: () => call("GET", "/api/metrics/app"),
  fileUrl: (sid: string, runId: string, rel: string) =>
    `/api/sessions/${sid}/runs/${runId}/files/${rel.split("/").map(encodeURIComponent).join("/")}`,
};
