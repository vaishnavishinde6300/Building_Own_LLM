"""STARTER FILE. Find TYPE HERE and type the missing lines with me.
The finished version is part1/catchup/step1_count_pairs.py.

Step 1 (0:05). An LLM is a next-token predictor.

The simplest predictor: count which character follows which.
No neural network yet. The loss printed at the end is the number
our GPT has to beat later. 'Test text' is the last 10% of the text,
held back so we can test on text the predictor never saw.

Run:  uv run python part1/starter/step1_count_pairs.py
"""
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "tinyshakespeare.txt"
text = DATA.read_text(encoding="utf-8")
print(f"characters in the text: {len(text):,}")

# Hold back the last 10% so we can test on text the counts never saw.
split = int(len(text) * 0.9)
train_text, test_text = text[:split], text[split:]

chars = sorted(set(text))
print(f"distinct characters:    {len(chars)}")

# counts[a][b] = how many times b came right after a
# ======================================================================
# TYPE HERE (3 lines): count which character follows which
# ======================================================================

print("\nmost common characters after 'q':", counts["q"].most_common(3))
print("most common characters after 't':", counts["t"].most_common(3))


def next_char_probs(a):
    """Probability of each character coming after a (add 1 so nothing is zero)."""
    total = sum(counts[a].values()) + len(chars)
    return {b: (counts[a][b] + 1) / total for b in chars}


probs_cache = {a: next_char_probs(a) for a in chars}


def loss(sample_text):
    total = 0.0
    for a, b in zip(sample_text, sample_text[1:]):
        total += -math.log(probs_cache[a][b])
    return total / (len(sample_text) - 1)


print(f"\nloss if we guess blindly (1 in {len(chars)}): {math.log(len(chars)):.3f}")
train_loss, test_loss = loss(train_text), loss(test_text)
print(f"loss of pair counting, training text:   {train_loss:.3f}")
print(f"loss of pair counting, test text:       {test_loss:.3f}")

# Another way to read a loss: e ** loss is the number of equally likely
# characters the predictor is torn between.
print(f"\nblind guessing is torn between {len(chars)} characters")
print(f"pair counting is torn between about {math.exp(test_loss):.0f}")

# Generate: pick the next character in proportion to the counts, repeat.
random.seed(1337)
ch = "\n"
out = []
for _ in range(300):
    p = probs_cache[ch]
    ch = random.choices(list(p.keys()), weights=list(p.values()))[0]
    out.append(ch)
print("\n--- 300 characters from pair counting ---")
print("".join(out))

# Why this is not enough: pair counting looks one character back.
# Our GPT will look 64 back. A counting table for that needs one row for
# every possible run of 64 characters.
print(f"\nrows needed to count 64 characters back: {float(len(chars) ** 64):.1e}")
print("Nobody can fill that table. So we stop counting and build a model that learns.")
