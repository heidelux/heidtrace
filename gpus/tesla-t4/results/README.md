# Results on the Tesla T4

One short summary per run: date, profile state, command, and the report or
kernel view. No large traces or model weights.

- 2026-12-10, host probes T1 to T5, eager and graph: token sums match the
  client in both modes; see [docs/results-vllm-t4.md](../../../docs/results-vllm-t4.md).
- 2026-12-11, device probe v1 in the attention and KV cache kernels: probes
  fire, greedy output unchanged; see [docs/probes.md](../../../docs/probes.md).
