"""Step 5 (1:30). Transformer block: stack the blocks, count the parameters.

New in this step: MultiHeadAttention, FeedForward, Block, GPT, and the demo.

Run:  uv run python part1/catchup/step5_transformer_block.py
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


class MultiHeadAttention(nn.Module):
    """Several heads side by side, results joined together."""

    def __init__(self):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(out)


# ---------------------------------------------------------------- transformer block
class FeedForward(nn.Module):
    """A small network applied to each position on its own."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Attention (tokens talk to each other), then feed-forward (each token thinks).
    'x + ...' is the residual connection: each part adds to x instead of replacing it."""

    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention()
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


# ---------------------------------------------------------------- the model
class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)      # what the token is
        self.pos_emb = nn.Embedding(block_size, n_embd)        # where the token is
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)              # a score for every possible next token

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_emb(idx) + self.pos_emb(torch.arange(T))
        x = self.blocks(x)
        logits = self.head(self.ln_f(x))                       # (B, T, vocab_size)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss



if __name__ == "__main__":
    tok, train_data, test_data = load_data()
    model = GPT(tok.vocab_size)

    def count(module):
        return sum(p.numel() for p in module.parameters())

    print("parameters (numbers the model can adjust)")
    print(f"  token embedding      {count(model.token_emb):>9,}")
    print(f"  position embedding   {count(model.pos_emb):>9,}")
    for i, block in enumerate(model.blocks):
        print(f"  block {i + 1}              {count(block):>9,}"
              f"   (attention {count(block.attn):,} + feed-forward {count(block.ffwd):,}"
              f" + layer norms {count(block.ln1) + count(block.ln2):,})")
    print(f"  final layer norm     {count(model.ln_f):>9,}")
    print(f"  output layer         {count(model.head):>9,}")
    print(f"  total                {count(model):>9,}")

    x, y = get_batch(train_data)
    logits, loss = model(x, y)
    print(f"\nlogits {tuple(logits.shape)}   (batch_size, block_size, vocab_size)")
    print(f"loss before any training: {loss.item():.3f}")
    print(f"blind guessing among {tok.vocab_size} tokens would give "
          f"{torch.log(torch.tensor(float(tok.vocab_size))).item():.3f}")
