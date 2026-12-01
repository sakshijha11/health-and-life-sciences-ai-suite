// Copyright © 2026 Intel Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import { useEffect } from "react";

const STEPS: [string, string][] = [
  ["Upload", "OME-Zarr (.zip), OME-TIFF, TIFF, PNG or JPEG. Uploads are size/format checked and stay in the session folder."],
  ["Describe", "Ask in plain language, e.g. “segment the nuclei and measure their area”. Input guardrails block diagnosis/treatment questions and redact PHI."],
  ["Plan", "The intent agent classifies the request; the planner composes a pipeline (DAG) from registered skills; the validator checks and repairs it."],
  ["Confirm", "You map image channels to the model inputs and approve the pipeline (human-in-the-loop). Toggle approval in the top bar."],
  ["Run", "Skills execute locally with OpenVINO on CPU / iGPU / NPU. Each step's time and CPU load appear in Pipeline Performance."],
  ["Report", "The reporter summarises counts and measurements; overlays and CSV tables can be downloaded. Every action is in the audit tab."],
];

export function GuideModal({ onClose }: { onClose: () => void }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" role="dialog" aria-modal="true" aria-label="Guide" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2>How the Microscopy Agent works</h2>
          <span className="modal-close" role="button" aria-label="Close" onClick={onClose}>✕</span>
        </div>
        <ol className="guide-steps">
          {STEPS.map(([t, d]) => (
            <li key={t}><b>{t}</b><span>{d}</span></li>
          ))}
        </ol>
        <p className="muted small">
          Research use only — not for diagnostic use. Data stays on this machine; the LLM (if enabled) is served locally by
          OpenVINO Model Server. Right panel: platform configuration, pipeline KPIs and live CPU / memory / GPU / NPU utilisation
          (HLS metrics-collector when configured, otherwise the built-in sampler).
        </p>
      </div>
    </div>
  );
}
