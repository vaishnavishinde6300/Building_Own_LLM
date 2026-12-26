"""Run this before the webinar. It checks the install and estimates how long
training will take on this laptop.

Run:  uv run python part1/check_setup.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "catchup"))

try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed. Run 'uv sync' in the project folder first.")

import step6_train as m

print(f"python {sys.version.split()[0]}, torch {torch.__version__}, "
      f"{torch.get_num_threads()} threads")
if not m.DATA.exists():
    sys.exit(f"Training text is missing: {m.DATA}")

tok, train_data, _ = m.load_data()
model = m.GPT(tok.vocab_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=m.learning_rate)

steps = 30
start = time.time()
for _ in range(steps):
    x, y = m.get_batch(train_data)
    _, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
per_step = (time.time() - start) / steps

minutes = per_step * m.max_steps / 60
print(f"{per_step * 1000:.0f} ms per training step")
print(f"estimated training time for {m.max_steps} steps: about {minutes:.0f} minutes "
      "(plus a little for the loss checks)")
if minutes > 12:
    print("That is slow. In the webinar, start training anyway and use the ready-made")
    print("checkpoint in checkpoints/pretrained/ for the generation step.")
print("Setup is fine.")
