# GPU profiles

One shared setup, `baseline.toml`, and one folder per GPU that changes only
what that GPU needs, so results stay comparable.

```text
gpus/
  baseline.toml         server, workload, host and device probes, checks
  tesla-t4/
    gpu.toml            extends = "baseline", [gpu], [status], [notes], overrides
    kernel-map.md       heidtrace kernel-map on this GPU
    doctor.md           heidtrace doctor on that machine
    results/            one short summary per run
```

```bash
heidtrace profile list                          # every GPU and what it overrides
heidtrace profile show tesla-t4                 # merged settings, with the source of each key
heidtrace profile new h100-sxm --collect        # new folder from this GPU, with kernel-map and doctor
heidtrace profile kernels h100-sxm --write      # device probe kernels -> probes/gpu-kernels/kernels.def
heidtrace session --profile h100-sxm --out runs/h100
```

Override a baseline key only when the GPU needs it (a bigger model on 80 GB,
other kernels in `[device_probes] kernels` when the GPU runs other ones) and
say why in `[notes]`. `[status] state` goes `new`, `mapped`, `host`,
`device`, `verified`. Machine details (GPU index, allowed GPUs, paths) come
from the environment, never from a profile.

The baseline changes only for a reason that holds on every GPU:

- 2026-12-14: first baseline, from the Tesla T4 runs.
- 2026-12-15: `reduce_segments` added to the device probe kernels, and the
  kernels are written as `"<point> <short> <kernel>"`.
