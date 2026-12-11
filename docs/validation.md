# Checking the probes

`heidtrace launch-mix` calls the CUDA driver API itself: plain launches,
`cuLaunchKernelEx` launches (the path Triton uses), and CUDA Graph replays.
Every probed call comes from the program, so the expected count is exact, and
the buffer it reads back shows how many kernels ran on the GPU.
`probes/launch-count` counts the same calls from the outside:

```bash
make -C probes/launch-count BPFTIME_SRC=$BPFTIME_SRC
bash scripts/run.sh launch-count out/mix -- heidtrace launch-mix --eager 200 --ex 40 --replays 100
heidtrace launch-mix --check out/mix
```

```text
function              program      probe
cuLaunchKernel            213        213  ok
cuLaunchKernelEx           40         40  ok
cuGraphLaunch             100        100  ok
all counts match for pid 129110
```

An earlier check with PyTorch launches matched CUPTI as well.
