"""Time the start-up steps of a PyTorch and vLLM process separately.

Run it once without the bpftime agent and once under probes/launch-count/run.sh
to see which step the agent slows down:

    python tools/startup_split.py
    bash probes/launch-count/run.sh out/startup -- python tools/startup_split.py
"""
import time

t0 = time.time()
import torch  # noqa: E402

t1 = time.time()
torch.zeros(1).cuda()
torch.cuda.synchronize()
t2 = time.time()
import vllm  # noqa: E402,F401

t3 = time.time()
print(f"import torch {t1 - t0:.1f}s  cuda init {t2 - t1:.1f}s  import vllm {t3 - t2:.1f}s")
