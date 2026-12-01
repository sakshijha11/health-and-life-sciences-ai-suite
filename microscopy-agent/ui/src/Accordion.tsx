// Copyright © 2026 Intel Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import { useState, type ReactNode } from "react";

export function Accordion({ title, children, defaultOpen = true, extra }: {
  title: string;
  children: ReactNode;
  defaultOpen?: boolean;
  extra?: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="accordion">
      <div className="accordion-header" onClick={() => setOpen(!open)}>
        <h3>{title}</h3>
        <span className="accordion-extra">{extra}</span>
        <span className="accordion-toggle" aria-label={open ? "Collapse" : "Expand"} role="button">
          {open ? "\u25BC" : "\u25B6"}
        </span>
      </div>
      {open && <div className="accordion-content">{children}</div>}
    </div>
  );
}
