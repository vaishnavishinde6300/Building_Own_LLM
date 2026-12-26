"""Step 3 (0:35). Special tokens: new tokens for the tokenizer and the model.

New in this step: ChatTokenizer, grow_vocab, load_base, encode_example,
get_batch.

The Part 1 model knows 65 tokens, one per character. The template needs
three more: <|user|>, <|assistant|> and <|end|>. So:

  1. the tokenizer learns that each marker is one token, not nine characters
  2. the model gets three more rows in its embedding table and three more
     scores in its output layer. Everything else is kept as it was trained.
  3. a training batch is built from examples, and the loss looks only at
     the answer

Run:  uv run python part2/catchup/step3_special_tokens.py
"""
import random
import re
import sys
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
seed = 1337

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


if __name__ == "__main__":
    torch.manual_seed(seed)
    train_examples, test_examples = load_examples()

    base_tok, model = gpt.load_checkpoint()
    print("\n1. The tokenizer")
    tok = ChatTokenizer(base_tok.chars)
    text = template("First word of: my lord", "my")
    ids = tok.encode(text)
    print(f"  vocabulary size: {base_tok.vocab_size} characters + {len(SPECIAL)} special tokens = {tok.vocab_size}")
    print(f"  {text}")
    print(f"  -> {ids}")
    print(f"  {len(text)} characters, {len(ids)} tokens: each special token is one id "
          f"({', '.join(f'{s} = {tok.stoi[s]}' for s in SPECIAL)})")
    assert tok.decode(ids) == text

    print("\n2. The model")
    before = sum(p.numel() for p in model.parameters())
    grow_vocab(model, tok.vocab_size)
    after = sum(p.numel() for p in model.parameters())
    print(f"  parameters before: {before:,}")
    print(f"  parameters after:  {after:,}   ({after - before} new: {len(SPECIAL)} rows of "
          f"{gpt.n_embd} in the embedding table, {len(SPECIAL)} rows of {gpt.n_embd} + 1 in the output layer)")

    print("\n3. One training row: the input, and the next token where the loss looks")
    x, y = encode_example(tok, "First word of: my lord", "my")
    print(f"  {'position':>8}  {'input':<17}next token to predict")
    for pos in range(len(ids) - 1):
        target = "(not scored)" if y[pos] == IGNORE else repr(tok.pieces[y[pos]])
        print(f"  {pos:>8}  {tok.pieces[x[pos]]!r:<17}{target}")
    print(f"  positions {len(ids) - 1} to {gpt.block_size - 1} hold <|end|> and are not scored")

    print("\n4. Before any fine-tuning")
    x, y = get_batch(tok, train_examples)
    _, loss = model(x, y)
    print(f"  loss on the answers: {loss.item():.3f}")
    print("  The model has the new tokens but has never seen them used. Step 4 trains it.")
