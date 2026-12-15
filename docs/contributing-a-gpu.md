# Running heidtrace on your GPU

heidtrace has been traced end to end on one GPU, a Tesla T4 (sm_75). This
guide is for anyone with a different NVIDIA GPU who wants to help map what
can be observed inside the kernels of an inference server on it. There are
three levels. Level 1 takes a few minutes and is already a useful result.

Everything here runs as a normal user. Nothing needs root, and nothing
changes the driver, the CUDA installation, or the server.

## What we want to learn per GPU

1. **Which kernels can carry a device probe.** A device probe needs PTX that
   compiles for the GPU. On the T4 only Triton kernels qualify. Prebuilt
   libraries (PyTorch, cuBLAS, vLLM's `_C`) ship machine code for many GPUs
   but PTX for few. We expect the picture to change on sm_80, sm_90, and
   sm_100, and we do not know how.
2. **Whether the probes run and leave the output unchanged.**
3. **What the kernels look like from inside:** block durations, blocks per
   launch, and how evenly the blocks spread over the SMs, at real batch
   sizes on a large GPU.

## Level 1: map the kernels (no bpftime)

You need the CLI (`bash scripts/build-cli.sh`, Rust and glibc 2.39 or newer)
and the Python environment you serve from.

1. Run your inference server once, normally, so the Triton cache
   (`~/.triton/cache`, or `TRITON_CACHE_DIR`) holds the kernels it compiled.
   Any model and any short workload will do.
2. In the same environment:

   ```bash
   heidtrace doctor --markdown doctor.md
   heidtrace kernel-map --markdown map.md
   heidtrace kernel-map --grep attention     # optional: list the attention kernels
   heidtrace gpu --once > gpu.txt
   ```

3. Open a [GPU report](https://github.com/heidelux/heidtrace/issues/new?template=new-result.yml)
   and paste `doctor.md` and `map.md`. If the kernel list is long, attach
   `map.md` as a file.

Or, to send a pull request instead of an issue, let heidtrace make the GPU's
folder with both reports in it:

```bash
heidtrace profile new h100-sxm --collect --python /path/to/venv/bin/python
heidtrace profile list
```

This creates `gpus/h100-sxm/` with `gpu.toml` (it extends the shared
baseline), `doctor.md`, `kernel-map.md`, and `results/`. See
[gpus/README.md](../gpus/README.md) for how profiles work and when to
override a baseline key.

`kernel-map` reads the libraries; it does not load them or run anything on
the GPU. `--python /path/to/python` picks another environment, and
`--arch sm_90` maps for a GPU other than the one in the machine.

## Level 2: host probes on a serving run

You need bpftime built user-locally with CUDA attach and the LLVM JIT. Follow
the bpftime README, then:

```bash
export BPFTIME_SRC=/path/to/bpftime
export CUDA_VISIBLE_DEVICES=0                 # exactly one GPU
make -C probes/host-events BPFTIME_SRC=$BPFTIME_SRC
TARGET_SETS_PRELOAD=1 bash scripts/run.sh host-events out/graph -- \
    heidtrace session --profile <your-gpu> --out out/graph/session --mode graph
heidtrace timeline out/graph
```

`--profile` takes the model, attention backend, and workload from
`gpus/<your-gpu>/gpu.toml`, which are the baseline's unless the profile
overrides them. If the baseline model does not fit, override `[server] model`
in the profile and say why in `[notes]`.

Send `out/graph/analysis/report.md` and the `heidtrace doctor` report, or put
a short summary in `gpus/<your-gpu>/results/`. Do not
send `probe.out` unless asked; it can be large.

Expect start-up to take several minutes: `import torch` is slow under the
bpftime agent ([known issue 1](known-issues.md)).

## Level 3: device probes inside the Triton kernels

1. Apply [`patches/bpftime-cuLaunchKernelEx.patch`](../patches/bpftime-cuLaunchKernelEx.patch)
   to bpftime and rebuild. `heidtrace doctor` shows whether the hook is in.
2. Collect the PTX of the Triton kernels from the cache filled in level 1
   into one directory, one file per kernel name. If the cache holds several
   variants of a kernel, start from an empty cache and run the server once.
3. Run vLLM offline in one process, so the agent lives in exactly one
   process:

   ```bash
   make -C probes/gpu-kernels BPFTIME_SRC=$BPFTIME_SRC
   export BPFTIME_CUDA_LATE_PTX_DIR=/path/to/ptx
   VLLM_ENABLE_V1_MULTIPROCESSING=0 bash scripts/run.sh gpu-kernels out/g1 -- \
       python your_offline_script.py --enforce-eager
   heidtrace top out/g1/probe.out --replay --plain > g1-view.txt
   ```

4. Compare the generated text with a run without the probe (greedy decoding,
   same prompts). Send `g1-view.txt`, `out/g1/probe.out` (it is small: one
   line per kernel per second), and whether the outputs matched.

Set `HEIDTRACE_SM_COUNT` to the number of SMs of your GPU if the SM spread
panel guesses wrong.

## What not to send

Model weights, raw traces of more than a few megabytes, prompts or outputs
you may not share, host names, user names, or credentials.

## If something breaks

`heidtrace doctor` first. Then check [known-issues.md](known-issues.md). A
failure is a result too: "the agent crashed on sm_90 with this message" is
worth an issue.
