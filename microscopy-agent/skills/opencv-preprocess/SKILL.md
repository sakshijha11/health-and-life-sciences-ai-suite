---
name: opencv-preprocess
description: Map a multi-channel microscopy plane stack to an 8-bit RGB view (configurable channel-mapping strategy), contrast-normalise it with OpenCV and split it into an overlapping tile grid for model inference, while keeping the raw native-bit-depth planes for quantitative measurement. Required before any detection/segmentation model.
license: Apache-2.0
metadata:
  tickets: "ITEP-96802"
  category: "preprocess"
---

# OpenCV preprocess (channel mapping + normalise + grid split)

Models consume 8-bit RGB (Geti reader contract: `(H, W, 3)` after channel
mapping, or 1-channel grayscale). Raw channels are never discarded: they ride
along in the TileSet so intensity is measured at native bit depth later.

## Channel-mapping strategies (`channel_mapping.strategy`)
| strategy | meaning |
|---|---|
| `auto` (default) | 3 ch -> identity; 1 ch -> grayscale; 2 ch -> (c0, c1, c0); >3 ch -> first three channels **(ask the user when possible)** |
| `rgb` | `channels: [r, g, b]` — indices or channel names mapped to R, G, B |
| `groups` | `groups: [[...], [...], [...]]` — max-projection of each channel group into R, G, B |
| `grayscale` | `channels: [c]` — one channel replicated to 3 |
| `mean` | mean of all channels replicated to 3 |

## Other parameters
- `lo_pct` / `hi_pct` (1 / 99): per-channel percentile stretch.
- `clahe` (false): OpenCV CLAHE local contrast on each mapped channel.
- `denoise_sigma` (0): Gaussian blur sigma (px) before stretching.
- `tile_size` (640, 0 = whole image) and `overlap` (64): grid split.

## Output
`tiles: TileSet`
