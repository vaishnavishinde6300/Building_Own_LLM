"""Step 4 (0:55). Fine-tuning: the Part 1 training loop, on the new data.

New in this step: ask, estimate_loss, finetune.

Fine-tuning means: do not start from random numbers, start from a model that
is already trained (pre-trained), and train it some more on different data. The three
lines in the middle of the loop are the same three lines as in Part 1.

Watch two things while it runs: the loss falls, and the answers printed
every 500 steps turn from Shakespeare into answers.

Run:  uv run python part2/catchup/step4_finetune.py
"""
import os
import platform
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "part1" / "catchup"))
import step7_generate as gpt       # the complete Part 1 program

# ---------------------------------------------------------------- settings
n_train = 20000          # training examples
n_test = 500             # test examples, built from phrases the training never saw
max_phrase = 20          # longest phrase, in characters
batch_size = 32          # examples per training step
max_steps = 3000         # fine-tuning steps
learning_rate = 1e-3
eval_every = 250         # print the loss this often
sample_every = 500       # print some answers this often
seed = 1337

INSTRUCT = ROOT / "checkpoints" / "tinygpt_instruct.pt"                    # written by your own fine-tuning run

# ---------------------------------------------------------------- instruction data
NUMBER = ["zero", "one", "two", "three", "four"]

# instruction -> the Python that works out the right answer
TASKS = {
    "In capitals: ":     lambda phrase: phrase.upper(),
    "Backwards: ":       lambda phrase: phrase[::-1],
    "First word of: ":   lambda phrase: phrase.split()[0],
    "Last word of: ":    lambda phrase: phrase.split()[-1],
    "Count the words: ": lambda phrase: NUMBER[len(phrase.split())],
}


def template(instruction, answer=None):
    """The fixed shape of every example. Without an answer it stops after
    <|assistant|>, which is what we give the model when we want it to answer."""
    text = f"<|user|>{instruction}<|assistant|>"
    if answer is not None:
        text += f"{answer}<|end|>"
    return text


def load_words():
    """Shakespeare's words, split like Part 1: the last 10% is held back."""
    text = gpt.DATA.read_text(encoding="utf-8")
    split = int(len(text) * 0.9)
    return re.findall(r"[A-Za-z']+", text[:split]), re.findall(r"[A-Za-z']+", text[split:])


def random_phrase(words, rng):
    """One to four words that stand next to each other in the text."""
    n = rng.randint(1, 4)
    start = rng.randrange(len(words) - n)
    return " ".join(words[start:start + n])


def make_examples(words, n, rng, avoid=""):
    """n pairs of (instruction, answer). A phrase found in 'avoid' is skipped."""
    examples = []
    while len(examples) < n:
        phrase = random_phrase(words, rng)
        if len(phrase) > max_phrase or f" {phrase} " in avoid:
            continue
        task = rng.choice(list(TASKS))
        examples.append((task + phrase, TASKS[task](phrase)))
    return examples


def load_examples():
    train_words, test_words = load_words()
    rng = random.Random(seed)
    train_examples = make_examples(train_words, n_train, rng)
    # test phrases come from the held-back 10% and appear nowhere in the training text
    train_text = " " + " ".join(train_words) + " "
    test_examples = make_examples(test_words, n_test, rng, avoid=train_text)
    return train_examples, test_examples


# ---------------------------------------------------------------- tokenizer
SPECIAL = ["<|user|>", "<|assistant|>", "<|end|>"]


class ChatTokenizer:
    """The character tokenizer from Part 1 plus the special tokens.
    A special token is written with several characters but is one token."""

    def __init__(self, chars):
        self.chars = chars
        self.pieces = list(chars) + SPECIAL            # id -> the text it stands for
        self.stoi = {piece: i for i, piece in enumerate(self.pieces)}
        self.vocab_size = len(self.pieces)
        self.end = self.stoi["<|end|>"]
        # splits text at the special tokens and keeps them: 'a<|end|>b' -> 'a', '<|end|>', 'b'
        self.splitter = re.compile("(" + "|".join(re.escape(s) for s in SPECIAL) + ")")

    def encode(self, s):
        ids = []
        for part in self.splitter.split(s):
            if part in SPECIAL:
                ids.append(self.stoi[part])                    # one id for the whole marker
            else:
                ids.extend(self.stoi[ch] for ch in part)       # one id per character, as before
        return ids

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


# ---------------------------------------------------------------- the model
def grow_vocab(model, vocab_size):
    """Make room for new tokens. The embedding table gets more rows and the
    output layer gets more scores. The old rows are copied across, so the model
    keeps what it learned in Part 1. The new rows start as random numbers."""
    old_emb, old_head = model.token_emb, model.head
    old_size = old_emb.num_embeddings
    model.token_emb = nn.Embedding(vocab_size, gpt.n_embd)
    model.head = nn.Linear(gpt.n_embd, vocab_size)
    with torch.no_grad():
        model.token_emb.weight[:old_size] = old_emb.weight
        model.head.weight[:old_size] = old_head.weight
        model.head.bias[:old_size] = old_head.bias
    return model


def load_base():
    """The Part 1 model, grown to hold the special tokens. Not yet fine-tuned."""
    base_tok, model = gpt.load_checkpoint()
    tok = ChatTokenizer(base_tok.chars)
    return tok, grow_vocab(model, tok.vocab_size)


# ---------------------------------------------------------------- batches
IGNORE = -100        # PyTorch's loss skips every position whose target is -100


def encode_example(tok, instruction, answer):
    """One example as a row of block_size tokens, starting at position 0.

    x is the input. y is the token that comes next, as in Part 1, but only
    for the answer. Everywhere else y is IGNORE: we do not train the model
    to write instructions, only to answer them."""
    prompt = tok.encode(template(instruction))
    ids = prompt + tok.encode(answer + "<|end|>")
    x = torch.full((gpt.block_size,), tok.end)           # unused positions hold <|end|>
    y = torch.full((gpt.block_size,), IGNORE)
    x[:len(ids) - 1] = torch.tensor(ids[:-1])
    y[len(prompt) - 1:len(ids) - 1] = torch.tensor(ids[len(prompt):])
    return x, y


def get_batch(tok, examples):
    """batch_size random examples, one per row."""
    picks = torch.randint(len(examples), (batch_size,)).tolist()
    rows = [encode_example(tok, *examples[i]) for i in picks]
    return torch.stack([x for x, _ in rows]), torch.stack([y for _, y in rows])


# ---------------------------------------------------------------- asking
@torch.no_grad()
def ask(model, tok, instruction):
    """Put the instruction in the template, then predict one token at a time,
    as in Part 1. Two differences: we always take the top-scoring token, and
    we stop when the model predicts <|end|>. That is how it knows when to stop."""
    model.eval()
    idx = torch.tensor([tok.encode(template(instruction))], dtype=torch.long)
    start = idx.shape[1]
    while idx.shape[1] < gpt.block_size:          # the context window is the hard limit
        logits, _ = model(idx)
        next_id = logits[0, -1].argmax().item()   # the top-scoring token
        if next_id == tok.end:
            break
        idx = torch.cat([idx, torch.tensor([[next_id]])], dim=1)
    model.train()
    return tok.decode(idx[0, start:].tolist())


# ---------------------------------------------------------------- fine-tuning
@torch.no_grad()
def estimate_loss(model, tok, examples, batches=20):
    """Average loss over a few random batches (one batch alone is too noisy)."""
    model.eval()
    losses = [model(*get_batch(tok, examples))[1].item() for _ in range(batches)]
    model.train()
    return sum(losses) / len(losses)


def finetune():
    torch.manual_seed(seed)
    train_examples, test_examples = load_examples()
    tok, model = load_base()                      # start from the Part 1 weights
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    # one test instruction of each kind, to watch during training
    watch = [next(e for e in test_examples if e[0].startswith(task)) for task in TASKS]

    run_dir = ROOT / "runs"
    run_dir.mkdir(exist_ok=True)
    log_file = open(run_dir / f"finetune_{time.strftime('%Y%m%d_%H%M%S')}.log", "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"machine:    {platform.platform()}")
    log(f"processor:  {platform.processor() or platform.machine()}, "
        f"{os.cpu_count()} logical cores, torch uses {torch.get_num_threads()} threads")
    log(f"software:   python {platform.python_version()}, torch {torch.__version__}")
    log(f"model:      the Part 1 model + {len(SPECIAL)} special tokens, "
        f"{sum(p.numel() for p in model.parameters()):,} parameters")
    log(f"data:       {len(train_examples):,} training examples, {len(test_examples):,} test examples")
    log(f"training:   {max_steps} steps, batch {batch_size}, learning rate {learning_rate}")
    log()

    start = time.time()
    for step in range(max_steps + 1):
        if step % eval_every == 0:
            log(f"step {step:5d} | train loss {estimate_loss(model, tok, train_examples):.3f} | "
                f"test loss {estimate_loss(model, tok, test_examples):.3f} | "
                f"{time.time() - start:5.0f} s")
        if step % sample_every == 0:
            log("--- answers ---")
            for instruction, answer in watch:
                log(f"{instruction!r} -> {ask(model, tok, instruction)!r}   (right answer: {answer!r})")
            log("---------------")
        if step == max_steps:
            break

        x, y = get_batch(tok, train_examples)
        logits, loss = model(x, y)          # 1. predict, and measure how wrong
        optimizer.zero_grad()
        loss.backward()                     # 2. work out which way to nudge each parameter
        optimizer.step()                    # 3. nudge

    log(f"\nfine-tuning time: {time.time() - start:.0f} s")
    INSTRUCT.parent.mkdir(exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "chars": tok.chars,
        "special": SPECIAL,
        "settings": {"block_size": gpt.block_size, "n_embd": gpt.n_embd,
                     "n_head": gpt.n_head, "n_layer": gpt.n_layer},
    }, INSTRUCT)
    log(f"saved {INSTRUCT}")
    log_file.close()


if __name__ == "__main__":
    finetune()
