"""Step 1 (0:05). The Part 1 model does not answer. It continues.

We give the Part 1 model an instruction. It was trained to predict the next
character of Shakespeare, so it treats the instruction as the start of a play
and keeps writing. Nothing in its training said that an instruction is
something to act on.

Part 2 does not retype the model. It imports the finished Part 1 program,
part1/catchup/step7_generate.py, and calls it gpt.

Run:  uv run python part2/catchup/step1_base_model.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "part1" / "catchup"))
import step7_generate as gpt       # the complete Part 1 program

seed = 1337

INSTRUCTIONS = [
    "In capitals: my good lord",
    "Count the words: to be or not to be",
    "What is your name?",
]

if __name__ == "__main__":
    tok, model = gpt.load_checkpoint()
    torch.manual_seed(seed)
    for instruction in INSTRUCTIONS:
        idx = torch.tensor([tok.encode(instruction + "\n")], dtype=torch.long)
        out = gpt.generate(model, idx, 120, temperature=0.8)
        print("=" * 60)
        print(f"we type:    {instruction}")
        print("the model continues:")
        print(tok.decode(out[0].tolist())[len(instruction) + 1:])
    print("=" * 60)
    print("It never answers. To this model an instruction is only more text to continue.")
