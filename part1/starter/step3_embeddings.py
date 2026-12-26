"""STARTER FILE. Find TYPE HERE and type the missing lines with me.
The finished version is part1/catchup/step3_embeddings.py.

Step 3 (0:40). Embeddings and position.

A token id is only a label. The model needs a list of numbers (a vector)
for each token that it can adjust while learning. It also needs to know
where each token sits, so position gets a vector too.

New in this step: settings, load_data, get_batch, and the demo at the bottom.

Run:  uv run python part1/starter/step3_embeddings.py
"""
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

# ---------------------------------------------------------------- settings
block_size = 64      # context window: how many tokens the model can look back
n_embd = 128         # size of the vector that represents one token
n_head = 4           # attention heads per block
n_layer = 4          # transformer blocks stacked on top of each other
batch_size = 32      # sequences per training step
max_steps = 3000     # training steps
learning_rate = 1e-3
eval_every = 250     # print the loss this often
sample_every = 500   # print a sample this often
seed = 1337
threads = 4          # CPU threads; on this small model more threads ran slower in our test

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "tinyshakespeare.txt"
CHECKPOINT = ROOT / "checkpoints" / "tinygpt.pt"                    # written by your own training run
PRETRAINED = ROOT / "checkpoints" / "pretrained" / "tinygpt.pt"     # ready-made, for slow laptops

torch.manual_seed(seed)
torch.set_num_threads(min(threads, torch.get_num_threads()))


# ---------------------------------------------------------------- tokenizer
class CharTokenizer:
    """One number per character (built in step 2)."""

    def __init__(self, chars):
        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, s):
        return [self.stoi[ch] for ch in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


# ---------------------------------------------------------------- data
def load_data():
    text = DATA.read_text(encoding="utf-8")
    tok = CharTokenizer(sorted(set(text)))
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    split = int(len(data) * 0.9)          # last 10% is held back for testing
    return tok, data[:split], data[split:]


def get_batch(data):
    """Pick random windows. x is the input, y is x shifted one place left:
    for every position, y holds the token that actually came next."""
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[s:s + block_size] for s in starts])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x, y



if __name__ == "__main__":
    tok, train_data, test_data = load_data()
    print(f"tokens in training data: {len(train_data):,}   held back: {len(test_data):,}")

    x, y = get_batch(train_data)
    print(f"\none batch: x {tuple(x.shape)}  y {tuple(y.shape)}   (batch_size, block_size)")
    print(f"x[0] as text: {tok.decode(x[0].tolist())!r}")
    print(f"y[0] as text: {tok.decode(y[0].tolist())!r}   <- x[0] shifted by one")

    # ======================================================================
    # TYPE HERE (2 lines): the token embedding table and the position embedding table
    # ======================================================================
    print(f"\ntoken embedding table:    {tuple(token_emb.weight.shape)}  (vocab_size, n_embd)")
    print(f"position embedding table: {tuple(pos_emb.weight.shape)}  (block_size, n_embd)")

    # ======================================================================
    # TYPE HERE (3 lines): look up both for the batch x, and add them
    # ======================================================================
    print(f"\ntoken vectors    {tuple(e.shape)}  (batch_size, block_size, n_embd)")
    print(f"position vectors {tuple(p.shape)}")
    print(f"sum              {tuple(h.shape)}")

    a = tok.encode("a")[0]
    print(f"\nfirst 5 numbers of the vector for 'a' (random now, learned in training):")
    print(" ", [round(v, 3) for v in token_emb.weight[a, :5].tolist()])
