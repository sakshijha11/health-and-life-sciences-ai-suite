import { useState } from "react";
import type { Json } from "./api";
import { Dag } from "./Dag";

type Answer = (response: Json) => void;

export function ChannelPrompt({ req, onAnswer, disabled }: { req: Json; onAnswer: Answer; disabled: boolean }) {
  const names: string[] = req.payload.channel_names ?? [];
  const sug = req.payload.suggestion ?? { strategy: "rgb", channels: [0, 1, 2] };
  const [strategy, setStrategy] = useState<string>(sug.strategy ?? "rgb");
  const [chans, setChans] = useState<number[]>(
    (sug.channels ?? [0, 1, 2]).concat([0, 0, 0]).slice(0, 3).map((c: number | string) =>
      typeof c === "number" ? c : Math.max(0, names.indexOf(c)),
    ),
  );
  const slots = strategy === "rgb" ? ["Red", "Green", "Blue"] : strategy === "grayscale" ? ["Gray"] : [];
  const label = (i: number) => `${i}: ${names[i] ?? `channel ${i}`}`;
  const submit = () =>
    onAnswer({
      channel_mapping:
        strategy === "auto" ? { strategy } : { strategy, channels: chans.slice(0, slots.length) },
    });

  return (
    <div className="card prompt">
      <div className="card-title">Channel mapping</div>
      <p>{req.message}</p>
      <div className="row">
        <select value={strategy} onChange={(e) => setStrategy(e.target.value)} disabled={disabled}>
          <option value="rgb">RGB composite (3 channels)</option>
          <option value="grayscale">Single channel</option>
          <option value="auto">Automatic</option>
        </select>
        {slots.map((slot, i) => (
          <label key={slot} className={`slot slot-${slot.toLowerCase()}`}>
            {slot}
            <select
              value={chans[i]}
              disabled={disabled}
              onChange={(e) => setChans(chans.map((c, j) => (j === i ? Number(e.target.value) : c)))}
            >
              {Array.from({ length: Math.max(names.length, 3) }, (_, k) => (
                <option key={k} value={k}>
                  {label(k)}
                </option>
              ))}
            </select>
          </label>
        ))}
        <button onClick={submit} disabled={disabled}>
          Use these channels
        </button>
      </div>
    </div>
  );
}

export function ReviewPrompt({ req, onAnswer, disabled }: { req: Json; onAnswer: Answer; disabled: boolean }) {
  const [feedback, setFeedback] = useState("");
  return (
    <div className="card prompt">
      <div className="card-title">Review results</div>
      <p>{req.message}</p>
      <div className="row">
        <button onClick={() => onAnswer({ accepted: true })} disabled={disabled}>
          Accept
        </button>
      </div>
      <div className="row">
        <input
          value={feedback}
          maxLength={500}
          placeholder="What should change? e.g. use StarDist, also measure intensity"
          onChange={(e) => setFeedback(e.target.value)}
          disabled={disabled}
        />
        <button
          className="secondary"
          onClick={() => onAnswer({ accepted: false, feedback: feedback.trim() })}
          disabled={disabled || !feedback.trim()}
          title={`${req.payload.rounds_left ?? 0} re-plan(s) left`}
        >
          Re-plan with feedback
        </button>
      </div>
    </div>
  );
}

export function ApprovalPrompt({ req, onAnswer, disabled }: { req: Json; onAnswer: Answer; disabled: boolean }) {
  return (
    <div className="card prompt">
      <div className="card-title">Approve pipeline</div>
      <p>{req.message}</p>
      <Dag graph={req.payload.graph} />
      <div className="row">
        <button onClick={() => onAnswer({ approved: true })} disabled={disabled}>
          Run
        </button>
        <button className="secondary" onClick={() => onAnswer({ approved: false })} disabled={disabled}>
          Cancel
        </button>
      </div>
    </div>
  );
}
