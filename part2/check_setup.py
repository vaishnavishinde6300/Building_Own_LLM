"""Run this before Part 2. It checks the install, downloads the small open
model (about 270 MB, the first time only) and estimates how long fine-tuning
will take on this laptop.

Run:  uv sync
      uv run python part2/check_setup.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "catchup"))

try:
    import torch
    import transformers
except ImportError:
    sys.exit("A library is missing. Part 2 adds one, so run 'uv sync' in the project folder again.")

import step5_ask as ours
import step6_open_model as open_

sys.stdout.reconfigure(errors="replace")
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, "
      f"transformers {transformers.__version__}, {torch.get_num_threads()} threads")

# 1. our model: time a few fine-tuning steps
torch.manual_seed(ours.seed)
train_examples, _ = ours.load_examples()
tok, model = ours.load_base()
optimizer = torch.optim.AdamW(model.parameters(), lr=ours.learning_rate)

steps = 30
start = time.time()
for _ in range(steps):
    x, y = ours.get_batch(tok, train_examples)
    _, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
per_step = (time.time() - start) / steps

minutes = per_step * ours.max_steps / 60
print(f"{per_step * 1000:.0f} ms per fine-tuning step")
print(f"estimated fine-tuning time for {ours.max_steps} steps: about {minutes:.0f} minutes "
      "(plus a little for the loss checks)")
if minutes > 8:
    print("That is slow. If this is a laptop on battery, plug it in and run this again.")
    print("In the webinar, start fine-tuning anyway and use the ready-made checkpoint,")
    print("checkpoints/pretrained/tinygpt_instruct.pt, for the steps after it.")
if not ours.PRETRAINED.exists():
    sys.exit(f"The ready-made checkpoint is missing: {ours.PRETRAINED}")

# 2. the open model: download it now, not during the webinar
open_tok, open_model = open_.load_open_model()
start = time.time()
answer = open_.ask_open(open_model, open_tok, "What is the capital of France?")
print(f"the open model answers: {answer!r}   ({time.time() - start:.0f} s)")
print("Setup is fine.")
