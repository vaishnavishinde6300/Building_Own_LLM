"""Step 8 (2:17). From this to a real LLM: the scale gap.

Same architecture, different numbers. This file counts the parameters our
code would have at the settings of GPT-2, the 2019 model whose settings
are published. No model is built here, it is only arithmetic.

Run:  uv run python part1/catchup/step8_scale_gap.py
"""


def count_parameters(vocab_size, block_size, n_embd, n_layer):
    """Parameter count of the GPT class from step 5."""
    token_emb = vocab_size * n_embd
    pos_emb = block_size * n_embd
    attention = 3 * n_embd * n_embd + (n_embd * n_embd + n_embd)   # query, key, value + proj
    feed_forward = (n_embd * 4 * n_embd + 4 * n_embd) + (4 * n_embd * n_embd + n_embd)
    layer_norms = 2 * 2 * n_embd
    block = attention + feed_forward + layer_norms
    final_norm = 2 * n_embd
    output_layer = n_embd * vocab_size + vocab_size
    total = token_emb + pos_emb + n_layer * block + final_norm + output_layer
    return total, output_layer


ours, _ = count_parameters(vocab_size=65, block_size=64, n_embd=128, n_layer=4)
assert ours == 816_705, "should match the total printed in step 5"

print(f"{'model':<14}{'vocab':>8}{'context':>9}{'n_embd':>8}{'blocks':>8}{'parameters':>16}")
print(f"{'ours':<14}{65:>8,}{64:>9,}{128:>8,}{4:>8}{ours:>16,}")
for name, n_embd, n_layer in [("GPT-2 small", 768, 12), ("GPT-2 XL", 1600, 48)]:
    total, output_layer = count_parameters(50257, 1024, n_embd, n_layer)
    print(f"{name:<14}{50257:>8,}{1024:>9,}{n_embd:>8,}{n_layer:>8}{total:>16,}")
    shared = total - output_layer
    print(f"{'':<14}GPT-2 reuses the token embedding table as the output layer:"
          f" {shared:,}  ({shared / ours:,.0f} times ours)")
print("\nGPT-2's published sizes are a little higher (124 million for small): its query,")
print("key and value layers also have bias terms, which our Head leaves out.")

print("\nTraining a model from random numbers on a lot of text, as we did today,")
print("is called pre-training. Part 2 starts from our pre-trained model and")
print("fine-tunes it to follow instructions.")
