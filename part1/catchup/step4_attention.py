"""Step 4 (0:55). Attention, in code.

Run step4a_attention_by_hand.py first: it is the worked example on four tokens.
This file is the same four steps as a PyTorch module, for a whole batch.

New in this step: class Head, and the demo at the bottom.

Run:  uv run python part1/catchup/step4_attention.py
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


# ---------------------------------------------------------------- attention
class Head(nn.Module):
    """One attention head: the four steps we worked by hand."""

    def __init__(self, head_size):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # lower triangle of ones: position t may look at positions 0..t only
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x, return_weights=False):
        B, T, C = x.shape
        q = self.query(x)                                  # what am I looking for?
        k = self.key(x)                                    # what do I contain?
        v = self.value(x)                                  # what do I pass on?
        scores = q @ k.transpose(-2, -1)                   # 1. score = query . key
        scores = scores / k.shape[-1] ** 0.5               #    (scale by sqrt(head size))
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # 2. hide the future
        weights = F.softmax(scores, dim=-1)                # 3. scores -> weights that sum to 1
        out = weights @ v                                  # 4. weighted sum of values
        return (out, weights) if return_weights else out



if __name__ == "__main__":
    tok, train_data, test_data = load_data()
    x, y = get_batch(train_data)
    token_emb = nn.Embedding(tok.vocab_size, n_embd)
    pos_emb = nn.Embedding(block_size, n_embd)
    h = token_emb(x) + pos_emb(torch.arange(block_size))

    head = Head(head_size=n_embd // n_head)
    out, weights = head(h, return_weights=True)
    print(f"input   {tuple(h.shape)}   (batch_size, block_size, n_embd)")
    print(f"weights {tuple(weights.shape)}    (batch_size, block_size, block_size)")
    print(f"output  {tuple(out.shape)}    (batch_size, block_size, head_size)")

    print(f"\nattention weights of the first 5 tokens of sequence 0: "
          f"{tok.decode(x[0, :5].tolist())!r}")
    print("row = the token that is looking, column = the token it looks at")
    for row in weights[0, :5, :5].tolist():
        print("  " + "  ".join(f"{w:.2f}" for w in row))
    print("Zeros above the diagonal: no token can see the future.")
    print("Every row sums to 1. The weights mean nothing yet: nothing is trained.")
