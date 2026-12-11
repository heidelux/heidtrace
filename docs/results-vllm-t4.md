# First results: host probes on vLLM, Tesla T4

One session of 20 streaming requests (sequential, a burst of 8, and 8
staggered) with Qwen2.5-1.5B-Instruct on vLLM 0.11.0, traced with the host
probes T1 to T5.

| | CUDA Graph mode | eager mode |
|---|---:|---:|
| events recorded, dropped | 88,018, 0 | 110,526, 0 |
| engine steps while serving | 291 | 252 |
| sum of batch sizes seen on the GPU | **699** | **677** |
| tokens received by the clients | **699** | **677** |
| requests matched to their connection | 20 of 20 | 20 of 20 |
| steps where streamed tokens match the GPU batch | 97.9% | 100% |
| decode step, median | 15.0 ms | 22.2 ms |
| kernel launches per decode step | 22 + 1 graph replay | 361 |

- The batch size read from the token copy adds up to exactly the number of
  tokens the clients received.
- While new requests arrive during streaming, clients see gaps of 34 to 41 ms
  between tokens. In the same phase the engine runs its steps back to back
  (at most 0.5 ms apart) and no step takes longer than 18.8 ms (CUDA Graph)
  or 23.9 ms (eager). The delay is in the API server, not on the GPU.
- In CUDA Graph mode the API server then sends two tokens in one chunk,
  which explains the remaining 2.1%.
- A short prompt that joins a running batch adds only 1 to 2 ms to its step.
  Every step that copies extra input buffers to the GPU is one where a
  request joined or left the batch.

The setup is listed under "Tested setup" in the [README](../README.md).
