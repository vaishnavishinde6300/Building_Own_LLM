"""Step 4a (0:55). Attention worked by hand on four tokens.

Work this on the slide and on paper first. This file only checks the arithmetic.
Plain Python, no PyTorch, until the last few lines.

Sentence:  my  card  was  blocked
(Words, so the example is easy to read. Our model does the same with characters.)
Question:  when the model stands on "blocked", which earlier tokens should it use?

Every token gets three small vectors (here 2 numbers each, chosen by hand;
in the real model they are learned):
  query - what am I looking for?
  key   - what do I contain?
  value - what do I pass on if someone looks at me?

Run:  uv run python part1/catchup/step4a_attention_by_hand.py
"""
import math

tokens = ["my", "card", "was", "blocked"]
query = [[1, 1], [1, 0], [0, 1], [0, 1]]
key   = [[1, 0], [0, 2], [1, 1], [0, 1]]
value = [[1, 0], [0, 4], [2, 2], [4, 0]]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def softmax(scores):
    exps = [math.exp(s) for s in scores]
    return [e / sum(exps) for e in exps]


# ---- the row for "blocked" (position 3), step by step
t = 3
print(f'Token that is looking: "{tokens[t]}"   query = {query[t]}\n')

print("1. score = query . key")
scores = []
for j in range(4):
    s = dot(query[t], key[j])
    scores.append(s)
    print(f'   {tokens[j]:8s} key {key[j]}  ->  '
          f'{query[t][0]}*{key[j][0]} + {query[t][1]}*{key[j][1]} = {s}')

print("\n2. hide the future")
print('   "blocked" is the last token, so nothing is hidden in this row.')

print("\n3. softmax: scores -> weights that sum to 1")
exps = [math.exp(s) for s in scores]
weights = softmax(scores)
for j in range(4):
    print(f"   {tokens[j]:8s} e^{scores[j]} = {exps[j]:.3f}   "
          f"{exps[j]:.3f} / {sum(exps):.3f} = {weights[j]:.3f}")

print("\n4. output = weighted sum of the values")
out = [sum(weights[j] * value[j][d] for j in range(4)) for d in range(2)]
for j in range(4):
    print(f"   {weights[j]:.3f} * {value[j]}   ({tokens[j]})")
print(f"   sum = [{out[0]:.3f}, {out[1]:.3f}]")
print('   "blocked" now carries information taken mostly from "card".')

# ---- all four rows, with the mask
print("\nAll four rows. Token t may only look at tokens 0..t:")
print("            " + "".join(f"{tok:>9s}" for tok in tokens))
all_weights = []
for t in range(4):
    row = softmax([dot(query[t], key[j]) for j in range(t + 1)]) + [0.0] * (3 - t)
    all_weights.append(row)
    print(f"   {tokens[t]:8s} " + "".join(f"{w:9.3f}" for w in row))

# ---- the same thing in PyTorch: this is what step 4 turns into a module
import torch
from torch.nn import functional as F

q, k, v = (torch.tensor(m, dtype=torch.float) for m in (query, key, value))
s = q @ k.T                                              # 1. scores
s = s.masked_fill(torch.tril(torch.ones(4, 4)) == 0, float("-inf"))  # 2. hide the future
w = F.softmax(s, dim=-1)                                 # 3. weights
o = w @ v                                                # 4. weighted sum
assert torch.allclose(w, torch.tensor(all_weights), atol=1e-6)
print("\nPyTorch, four lines, same weights. Output for every token:")
for t in range(4):
    print(f"   {tokens[t]:8s} [{o[t][0]:.3f}, {o[t][1]:.3f}]")
print("\nThe real Head also divides the scores by sqrt(head size) before the softmax.")
