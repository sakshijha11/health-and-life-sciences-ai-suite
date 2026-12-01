<!--hide_directive
```{eval-rst}
.. meta::
   :description: Troubleshooting the Microscopy Agent sample application.
   :keywords: troubleshooting, microscopy agent, OpenVINO Model Server, proxy
```
hide_directive-->

# Troubleshooting

## The health check shows `"reachable": false`

The application cannot reach OVMS.

- Check that the container is running: `docker ps --filter name=micro-ovms`.
- Check that the models are listed: `curl --noproxy '*' http://127.0.0.1:8000/v3/models`.
  After a restart, OVMS needs several minutes to load the models.
- Behind a proxy, set `NO_PROXY=127.0.0.1,localhost` when starting the
  application, otherwise local requests go to the proxy.

The application keeps working in rules mode while the LLM is unreachable.

## Planning takes about a minute

LLM planning runs Qwen3-8B on the iGPU and is the slowest step. The pipeline
itself takes seconds. Repeated requests reuse a remembered plan and skip the
planner. Rules mode plans instantly.

## `guard_served` or `vlm_served` is `false`

The safety or vision model is not served under the expected name. Run
`deploy/ovms/setup_models.sh` again and start OVMS with `--config_path`, or set
`MICRO_GUARD_MODEL` and `MICRO_VLM_MODEL` to the served model names.

## The upload is rejected

The file failed the upload checks: unsupported format, a file larger than the
upload limit, an unsafe archive or too many pixels. The **Audit** tab shows the
reason.

## The result has a quality warning

The warning explains why the numbers should not be trusted, for example the
image is not a microscopy image, it is mostly noise, the objects are too small,
or the default channel mapping was used. Without named marker channels, the
classes are shape classes, not cell types.

## StarDist is not available

Convert the model once with `python tools/convert_stardist.py`. It writes the
OpenVINO IR to `models/stardist/`, the path used in `models.yaml`.

## The page does not load

Build the UI first: `(cd ui && npm ci && npm run build)`. The server serves
`ui/dist`.

## The application must be reached from another machine

The server binds to `127.0.0.1` and has no authentication. For access over a
network, keep it on `127.0.0.1` and use an SSH tunnel, or put an authenticating
reverse proxy in front of it.
