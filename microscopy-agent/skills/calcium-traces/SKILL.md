---
name: calcium-traces
description: Analyse a calcium-imaging / fluorescence time-lapse (multi-frame TIFF or OME-TIFF with a T axis, e.g. GCaMP or Fluo-4) - find active cells (ROIs), extract per-cell fluorescence traces, compute dF/F, detect calcium transients (peaks) and report event counts, rates, amplitudes and synchrony. Use when the user asks about calcium, traces, waveforms, transients, spikes, firing or oscillations in a time series.
license: Apache-2.0
metadata:
  category: "analysis"
---

# Calcium traces (Ca fluorescence / waveform demo)

One self-contained skill that reads the whole time series itself (the 2D readers
only return a single time point).

1. **ROIs**: activity map = per-pixel max-over-time minus median-over-time
   (plus the mean image, so silent cells are found too), Gaussian smoothed, Otsu
   threshold, watershed split, area filter.
2. **Traces**: mean raw intensity per ROI per frame.
3. **dF/F**: F0 = running 20th percentile (window `baseline_window` frames), so slow
   photobleaching is removed; dF/F = (F - F0) / F0.
4. **Events**: `scipy.signal.find_peaks` on dF/F, prominence >= `k_sigma` x the
   robust noise (MAD) and >= `min_dff`, at least `min_gap` frames apart.
5. **Summary**: ROIs active / silent, events per ROI, rate (Hz when the frame
   interval is known from OME `TimeIncrement` or `frame_interval_s`), median
   amplitude, and synchrony (fraction of events that coincide, within one frame,
   with an event in at least 25 % of the other active ROIs).

## Parameters
`channel` (0), `frame_interval_s` (from metadata, else 1 frame = 1 unit),
`min_area_px` (20), `max_area_px` (5000), `baseline_window` (50), `k_sigma` (4),
`min_dff` (0.1), `min_gap` (3).

## Output
`report: Report` with `traces.csv` (frame x ROI dF/F), `cells.csv` (one row per
ROI: box, area, label active/silent, events, frames, rate, amplitude),
`events.csv`, `traces.png` (raster + traces), `overlay.png` (ROIs on the mean
image) and `summary.json`.

## Limits
Demo grade: rigid motion is not corrected and overlapping cells are not unmixed.
Not for clinical use.
