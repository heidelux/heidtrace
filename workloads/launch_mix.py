"""Known mix of eager kernel launches and CUDA Graph replays.

Used to validate the launch-count probe before tracing vLLM.

The measured region runs `--eager` single-kernel launches (`x.add_(1)`)
followed by `--replays` replays of one CUDA Graph that contains
`--graph-kernels` of the same kernel.

Process-wide counts also include start-up, warm-up, and graph capture, so
compare two runs with different settings and look at the difference:

    run A: --eager 100 --replays 50
    run B: --eager 200 --replays 100
    B - A: +100 kernel launch calls, +50 graph launch calls

With `--cupti`, the measured region runs under torch.profiler (CUPTI) and the
script prints the API calls and GPU kernels that CUPTI recorded.
"""

import argparse
import json

import torch


def build(graph_kernels):
    x = torch.zeros(1 << 20, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            x.add_(1)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(graph_kernels):
            x.add_(1)
    torch.cuda.synchronize()
    return x, graph


def measured(x, graph, eager, replays):
    for _ in range(eager):
        x.add_(1)
    for _ in range(replays):
        graph.replay()
    torch.cuda.synchronize()


API_NAMES = (
    "cudaLaunchKernel",
    "cudaLaunchKernelExC",
    "cudaGraphLaunch",
    "cuLaunchKernel",
    "cuLaunchKernelEx",
    "cuGraphLaunch",
)


def cupti_counts(x, graph, eager, replays):
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        measured(x, graph, eager, replays)

    api = {name: 0 for name in API_NAMES}
    gpu_kernels = 0
    for event in prof.events():
        if event.name in api:
            api[event.name] += 1
        if event.device_type == DeviceType.CUDA and "elementwise" in event.name:
            gpu_kernels += 1
    return {"api_calls": api, "gpu_add_kernels": gpu_kernels}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eager", type=int, default=100)
    parser.add_argument("--graph-kernels", type=int, default=10)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument("--cupti", action="store_true")
    args = parser.parse_args()

    x, graph = build(args.graph_kernels)
    result = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "eager": args.eager,
        "graph_kernels": args.graph_kernels,
        "replays": args.replays,
        "expected_measured": {
            "kernel_launch_calls": args.eager,
            "graph_launch_calls": args.replays,
            "gpu_add_kernels": args.eager + args.replays * args.graph_kernels,
        },
    }
    if args.cupti:
        result["cupti_measured"] = cupti_counts(x, graph, args.eager, args.replays)
    else:
        measured(x, graph, args.eager, args.replays)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
