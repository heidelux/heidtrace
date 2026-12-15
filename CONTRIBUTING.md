# Contributing to heidtrace

Thanks for helping. heidtrace is an open project for request-level GPU
tracing of LLM inference servers, built on eBPF with
[bpftime](https://github.com/eunomia-bpf/bpftime). It has only been tested on
one GPU with one server, so most of the useful work is still ahead of us.

## The two most useful contributions

1. **Run it on a different GPU or server.** The biggest unknown is which
   kernels can be probed on which hardware. `heidtrace doctor` and
   `heidtrace kernel-map` answer that in a few minutes without bpftime or
   root. Follow [docs/contributing-a-gpu.md](docs/contributing-a-gpu.md) and
   open a [GPU report](https://github.com/heidelux/heidtrace/issues/new?template=new-result.yml).
2. **Add a device probe for a new kernel.** `probes/gpu-kernels/` attaches to
   the vLLM Triton attention and KV-cache kernels (G1, G2). Adding a kernel
   is four small edits ([probes/gpu-kernels](probes/gpu-kernels/README.md#adding-a-kernel)).
   More kernels (MoE, sampling, FlashInfer) and the rest of
   [docs/roadmap.md](docs/roadmap.md) are the open direction.

Bug reports and CLI improvements are welcome too.

## Who we are looking for

heidtrace needs more hands than one GPU and one person can give. None of
these roles needs all the skills of the project.

| Role | What you would do | What helps | Start with |
|---|---|---|---|
| **GPU owner** | run levels 1 to 3 on a GPU we have not seen and send the profile | access to any NVIDIA GPU and a vLLM environment | [docs/contributing-a-gpu.md](docs/contributing-a-gpu.md) |
| **Kernel probe author** | add device probes for more kernels (MoE, sampling, FlashInfer), or read kernel arguments to map blocks to sequences | eBPF, CUDA or PTX, Triton | [probes/gpu-kernels](probes/gpu-kernels/README.md#adding-a-kernel), roadmap 1 and 2 |
| **Server integrator** | find host points T1 to T5 in another server (SGLang, TensorRT-LLM, llama.cpp) | the server's engine loop and its HTTP streaming path | [docs/probes.md](docs/probes.md), roadmap 4 |
| **bpftime contributor** | upstream the `cuLaunchKernelEx` hook, CUDA Graph support for device probes, the `import torch` slowdown | C++, bpftime internals | [patches/](patches), [docs/known-issues.md](docs/known-issues.md) |
| **AMD / ROCm** | a device probe path and a device counter source for AMD GPUs | ROCm, HIP | roadmap 5 |
| **CLI and views** | Rust, terminal views, reports, tests | Rust | `cli/`, the CI checks below |
| **Docs and site** | guides, diagrams, and the project site | writing | `docs/`, [heidelux.github.io](https://github.com/heidelux/heidelux.github.io) |

Say in an issue what you want to take on, so work is not done twice.

## Reporting results

Use the issue templates. For a run, please include the GPU and driver, the
server and its version, the model, and what you did. Attach `probe.out` or
the summarized counters, never model weights or large raw traces.

## Developing

The CLI is Rust, the probes are C. Build both as described in the README:

```bash
bash scripts/build-cli.sh          # CLI, needs Rust
make -C probes/host-events BPFTIME_SRC=/path/to/bpftime   # probes, needs clang + bpftime
```

The probes are built against the libbpf, bpftool, and `vmlinux.h` copies that
ship with bpftime, so set `BPFTIME_SRC` to a bpftime checkout.

## Before you open a pull request

- Keep changes small and focused. One concern per PR.
- Match the style around you: ASCII tables in the terminal views, honest
  status wording ("as far as we know" for any "first" claim), and no result
  numbers that were not actually measured.
- Run `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` in
  `cli/`. For probe changes, `bash scripts/ci-probes.sh` compiles every probe
  without a bpftime checkout.
- CI runs the same checks on every push and pull request, plus a smoke test
  of the CLI on a machine without a GPU and a kernel map of a real NVIDIA
  library. CI has no GPU, so probes are compiled there but run only by
  people with hardware: say in the PR which GPU you ran it on.
- Do not commit large traces, model weights, credentials, or SSH details.

## License

The eBPF probes in `probes/` are GPL-2.0. Everything else is MIT or
Apache-2.0, at your option. By contributing you agree to license your work
under the same terms. See [LICENSE](LICENSE).
