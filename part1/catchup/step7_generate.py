"""Step 7 (2:05). Generation: temperature and top-k.

New in this step: generate gets temperature and top_k, load_checkpoint,
and a command line. This is the complete program.

Run:  uv run python part1/catchup/step7_generate.py
      uv run python part1/catchup/step7_generate.py --temperature 0.5
      uv run python part1/catchup/step7_generate.py --temperature 1.5 --top_k 5
      uv run python part1/catchup/step7_generate.py --prompt "KING RICHARD:"
      uv run python part1/catchup/step7_generate.py --train      (train first)
"""
import argparse
import sys
import os
import platform
import time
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


# ---------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    """Predict one token, add it to the text, repeat.

    temperature: divide the scores before softmax. Below 1 the top choices
                 get more of the probability; above 1 the choices even out.
    top_k:       keep only the k highest-scoring tokens, drop the rest.
    """
    model.eval()
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -block_size:])     # the model only sees the last block_size tokens
        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            kth_best = torch.topk(logits, top_k).values[:, [-1]]
            logits[logits < kth_best] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, 1)
        idx = torch.cat([idx, next_id], dim=1)
    model.train()
    return idx


def load_checkpoint():
    path = CHECKPOINT if CHECKPOINT.exists() else PRETRAINED
    if not path.exists():
        sys.exit("No checkpoint found. Train one with:\n"
                 "  uv run python part1/catchup/step6_train.py")
    print(f"[loading {path.relative_to(ROOT)}]")
    ckpt = torch.load(path, weights_only=True)
    here = {"block_size": block_size, "n_embd": n_embd, "n_head": n_head, "n_layer": n_layer}
    if ckpt["settings"] != here:
        sys.exit(f"The checkpoint was trained with {ckpt['settings']}\n"
                 f"but the settings at the top of this file are {here}.\nMake them match.")
    tok = CharTokenizer(ckpt["chars"])
    model = GPT(tok.vocab_size)
    model.load_state_dict(ckpt["model"])
    return tok, model


# ---------------------------------------------------------------- training
@torch.no_grad()
def estimate_loss(model, data, batches=20):
    """Average loss over a few random batches (one batch alone is too noisy)."""
    model.eval()
    losses = [model(*get_batch(data))[1].item() for _ in range(batches)]
    model.train()
    return sum(losses) / len(losses)


def train():
    tok, train_data, test_data = load_data()
    model = GPT(tok.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    run_dir = ROOT / "runs"
    run_dir.mkdir(exist_ok=True)
    log_file = open(run_dir / f"train_{time.strftime('%Y%m%d_%H%M%S')}.log", "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"machine:    {platform.platform()}")
    log(f"processor:  {platform.processor() or platform.machine()}, "
        f"{os.cpu_count()} logical cores, torch uses {torch.get_num_threads()} threads")
    log(f"software:   python {platform.python_version()}, torch {torch.__version__}")
    log(f"model:      {n_layer} blocks, {n_head} heads, n_embd {n_embd}, "
        f"context {block_size}, {sum(p.numel() for p in model.parameters()):,} parameters")
    log(f"training:   {max_steps} steps, batch {batch_size}, learning rate {learning_rate}")
    log()

    start = time.time()
    for step in range(max_steps + 1):
        if step % eval_every == 0:
            log(f"step {step:5d} | train loss {estimate_loss(model, train_data):.3f} | "
                f"test loss {estimate_loss(model, test_data):.3f} | "
                f"{time.time() - start:5.0f} s")
        if step % sample_every == 0:
            sample = generate(model, torch.zeros((1, 1), dtype=torch.long), 200)
            log("--- sample ---")
            log(tok.decode(sample[0].tolist()))
            log("--------------")
        if step == max_steps:
            break

        x, y = get_batch(train_data)
        logits, loss = model(x, y)          # 1. predict, and measure how wrong
        optimizer.zero_grad()
        loss.backward()                     # 2. work out which way to nudge each parameter
        optimizer.step()                    # 3. nudge

    log(f"\ntraining time: {time.time() - start:.0f} s")
    CHECKPOINT.parent.mkdir(exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "chars": tok.chars,
        "settings": {"block_size": block_size, "n_embd": n_embd,
                     "n_head": n_head, "n_layer": n_layer},
    }, CHECKPOINT)
    log(f"saved {CHECKPOINT}")
    log_file.close()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="train before generating")
    parser.add_argument("--prompt", default="\n", help="text to continue")
    parser.add_argument("--tokens", type=int, default=300, help="how many tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=seed)
    args = parser.parse_args()

    if args.train:
        train()
    tok, model = load_checkpoint()
    torch.manual_seed(args.seed)
    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long)
    out = generate(model, idx, args.tokens, args.temperature, args.top_k)
    print(f"[temperature {args.temperature}, top_k {args.top_k}, seed {args.seed}]")
    print(tok.decode(out[0].tolist()))
