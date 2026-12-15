# GPU profile template

`heidtrace profile new <gpu>` writes a new profile from this folder, so
change the template here, not in the code. Folders whose name starts with
`_` are not profiles: `profile list` skips them.

A finished GPU folder holds:

| File | From | Level |
|---|---|---|
| `gpu.toml` | `heidtrace profile new <gpu>` | 0 |
| `doctor.md` | `heidtrace doctor --markdown`, or `--collect` | 1 |
| `kernel-map.md` | `heidtrace kernel-map --kernels --markdown`, or `--collect` | 1 |
| `results/YYYY-MM-DD-<what>.md` | one per host or device probe run | 2, 3 |

Move `[status] state` along as each level is done. The levels are described
in [docs/contributing-a-gpu.md](../../docs/contributing-a-gpu.md).
