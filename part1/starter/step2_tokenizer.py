"""STARTER FILE. Find TYPE HERE and type the missing lines with me.
The finished version is part1/catchup/step2_tokenizer.py.

Step 2 (0:20). Tokenizer: text to numbers and back.

Two tokenizers:
  1. CharTokenizer - one number per character. Simple, small vocabulary.
  2. BPE (byte pair encoding) - start from characters, then repeatedly merge
     the most frequent neighbouring pair into a new token. This is the idea
     behind the tokenizers of the large models.

Run:  uv run python part1/starter/step2_tokenizer.py
"""
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "tinyshakespeare.txt"


class CharTokenizer:
    def __init__(self, chars):
        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    # ======================================================================
    # TYPE HERE (4 lines): encode (text to numbers) and decode (numbers to text)
    # ======================================================================


def merge(ids, pair, new_id):
    """Replace every occurrence of pair in ids with new_id."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, chars, text, num_merges):
        self.base = CharTokenizer(chars)           # start from single characters
        self.merges = {}                       # (id, id) -> new id
        self.pieces = dict(self.base.itos)     # id -> the text it stands for
        ids = self.base.encode(text)
        for n in range(num_merges):
            pair_counts = Counter(zip(ids, ids[1:]))
            pair, count = pair_counts.most_common(1)[0]
            new_id = self.base.vocab_size + n
            ids = merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.pieces[new_id] = self.pieces[pair[0]] + self.pieces[pair[1]]
            if n < 10:
                print(f"  merge {n + 1:2d}: {self.pieces[pair[0]]!r} + "
                      f"{self.pieces[pair[1]]!r} -> {self.pieces[new_id]!r}"
                      f"   (seen {count:,} times)")
        self.vocab_size = self.base.vocab_size + num_merges

    def encode(self, s):
        ids = self.base.encode(s)
        for pair, new_id in self.merges.items():   # same order as training
            ids = merge(ids, pair, new_id)
        return ids

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


if __name__ == "__main__":
    text = DATA.read_text(encoding="utf-8")
    sentence = "First Citizen: hear me speak."

    print("1. Character tokenizer")
    chars = sorted(set(text))
    ctok = CharTokenizer(chars)
    ids = ctok.encode(sentence)
    print(f"  vocabulary size: {ctok.vocab_size}")
    print(f"  {sentence!r}")
    print(f"  -> {ids}")
    print(f"  -> {ctok.decode(ids)!r}")
    print(f"  tokens used: {len(ids)}")

    print("\n2. BPE tokenizer, 200 merges learned from the first 100,000 characters")
    btok = BPETokenizer(chars, text[:100_000], num_merges=200)
    ids = btok.encode(sentence)
    print(f"  vocabulary size: {btok.vocab_size}")
    print(f"  {sentence!r}")
    print(f"  -> {ids}")
    print(f"  -> {[btok.pieces[i] for i in ids]}")
    print(f"  tokens used: {len(ids)}")
    assert btok.decode(ids) == sentence

    sample = text[100_000:120_000]
    n_char, n_bpe = len(ctok.encode(sample)), len(btok.encode(sample))
    print(f"\n20,000 characters the BPE tokenizer did not train on:")
    print(f"  character tokens: {n_char:,}")
    print(f"  BPE tokens:       {n_bpe:,}   ({n_char / n_bpe:.2f} characters per token)")
    print("An API counts and bills these tokens, not characters or words.")

    print("\nFrom here our model uses the character tokenizer: 65 tokens keeps the")
    print("model small enough to train in minutes. The open model in Part 2 uses BPE.")
