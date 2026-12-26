"""Times a few training steps at different thread counts, to find the fastest
setting for this laptop. Plug the laptop in first.

Run:  uv run python part1/thread_test.py
"""
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "catchup"))

import torch
import step6_train as m

out_path = m.ROOT / "dry-runs" / f"{time.strftime('%Y-%m-%d_%H%M')}_thread-test.txt"
lines = []


def log(msg):
    print(msg, flush=True)
    lines.append(msg)


log(f"machine:   {platform.platform()}")
log(f"processor: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores")
log(f"software:  python {platform.python_version()}, torch {torch.__version__}")
log(f"default threads: {torch.get_num_threads()}")
log("")

tok, train_data, _ = m.load_data()
default = torch.get_num_threads()
for threads in sorted({1, 2, 4, 6, 8, default}):
    torch.set_num_threads(threads)
    torch.manual_seed(m.seed)
    model = m.GPT(tok.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=m.learning_rate)
    times = []
    for step in range(25):
        start = time.time()
        x, y = m.get_batch(train_data)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step >= 5:                      # the first few steps are warm-up
            times.append(time.time() - start)
    per_step = sum(times) / len(times)
    log(f"{threads:2d} threads: {per_step * 1000:6.0f} ms per step  ->  "
        f"{per_step * m.max_steps / 60:5.1f} minutes for {m.max_steps} steps")

out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\nsaved {out_path}")
