# GPU profiles

heidtrace is checked on many GPUs, most of them run by contributors. To keep
their results comparable, every GPU starts from one shared tracing setup, the
**baseline**, and changes only what that GPU needs.

![GPU profiles](../docs/img/gpu-profiles.png)

```text
gpus/
  baseline.toml           the shared setup: server, workload, probes, checks
  _template/              the empty profile that `profile new` copies
  tesla-t4/
    gpu.toml              extends = "baseline", plus [gpu] and any overrides
    kernel-map.md         heidtrace kernel-map on this GPU
    doctor.md             heidtrace doctor on the machine that ran it
    results/              one short summary per run
  <your-gpu>/             heidtrace profile new <your-gpu> --collect
```

## How a profile works

A `gpu.toml` names what it extends (`baseline`, or another profile such as
`h100-sxm` for a tuned variant) and holds three kinds of keys:

| Section | Meaning | Affects comparability |
|---|---|---|
| `[gpu]` | name, arch, SM count, memory, driver | no, it describes the GPU |
| `[status]`, `[notes]` | how far the GPU got, and why anything differs | no |
| anything else | an override of a baseline key, such as `[server] model` | **yes** |

Every key that is not in the file comes from the baseline. `heidtrace profile
show <gpu>` prints the merged settings with the source of each one, and marks
overrides as `(differs)`. A key the baseline does not know is reported as a
likely typo.

```console
$ heidtrace profile list
+----------+----------+-------+-----+-----------+-----------------------+---------+
| profile  | GPU      | arch  | SMs | state     | differs from baseline | files   |
+----------+----------+-------+-----+-----------+-----------------------+---------+
| baseline | -        | -     |   - | reference | (the reference)       |         |
| tesla-t4 | Tesla T4 | sm_75 |  40 | verified  | none                  | results |
+----------+----------+-------+-----+-----------+-----------------------+---------+
```

## Running with a profile

```bash
heidtrace session --profile tesla-t4 --out runs/t4-graph
heidtrace serve   --profile tesla-t4 --out runs/t4-serve
```

The profile sets the model, dtype, context length, memory share, attention
backend (`VLLM_ATTENTION_BACKEND`), extra vLLM arguments, and the workload.
Options given on the command line still win, and `marks.json` records which
profile a run used. The `[host_probes]`, `[device_probes]`, and `[checks]`
sections describe what `scripts/run.sh` runs and what a result must show; they
are not read by `session`.

## Adding a GPU

The empty profile is [_template/](_template). `heidtrace profile new` copies
it and fills `[gpu]` from the GPU in the machine; without a GPU at hand you
can copy the folder by hand. Folders whose name starts with `_` are not
profiles.

1. `heidtrace profile new <name> --collect --python /path/to/venv/bin/python`
   creates `gpus/<name>/` from the GPU in the machine, with `doctor.md` and
   `kernel-map.md`. Names use lowercase letters, digits, and `-`
   (`a100-80gb`, `h100-sxm`, `rtx-4090`).
2. Try the baseline unchanged first. Override a key only when the GPU needs it
   (a bigger model for an 80 GB card, `bfloat16` where the GPU supports it) and
   write the reason in `[notes]`.
3. Move `[status] state` along as you go: `new`, `mapped`, `host`, `device`,
   `verified` (the baseline checks pass).
4. Put a short summary of each run in `results/`. No large traces, model
   weights, host names, or credentials.

See [docs/contributing-a-gpu.md](../docs/contributing-a-gpu.md) for the three
levels of a GPU report.

## What never goes in a profile

Which GPU index to use, the GPUs a shared server allows, paths, and anything
about the machine's owner. Those come from the environment
(`CUDA_VISIBLE_DEVICES`, `HEIDTRACE_ALLOWED_GPUS`, `BPFTIME_SRC`), so the same
profile works on every machine with that GPU.

## Changing the baseline

The baseline changes only for a reason that holds on every GPU, because a
change makes older results incomparable with newer ones. Note each change here.

- 2026-12-14: first baseline, from the Tesla T4 runs of 2026-12-10 and 2026-12-11.

The diagram source is [docs/img/gpu-profiles.drawio](../docs/img/gpu-profiles.drawio).
