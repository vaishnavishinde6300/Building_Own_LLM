"""Step 6 (1:40). A small open model: the same parts, with bigger numbers.

SmolLM2-135M-Instruct is a small open model from Hugging Face. Anyone may
download its weights and run them. It is small enough for a laptop with no
GPU. The first run downloads about 270 MB.

New in this step: load_open_model, open_template, ask_open.

Four things to look at:
  1. it has the same settings as our model, with bigger numbers
  2. it has a template with special tokens, like ours
  3. it gives a score to every token in its vocabulary, like ours
  4. the loop from our ask() runs it

Run:  uv run python part2/catchup/step6_open_model.py
      uv run python part2/catchup/step6_open_model.py --ask "What is the capital of France?"
      uv run python part2/catchup/step6_open_model.py --chat
"""
import argparse
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # a Windows notice we do not need

import torch
from torch.nn import functional as F

import step5_ask as ours           # the complete Part 2 program for our model
from step5_ask import gpt          # the complete Part 1 program

OPEN_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


# ---------------------------------------------------------------- the open model
def load_open_model():
    """Download the model on the first run, then load it from the disk."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging
    except ImportError:
        sys.exit("The transformers library is not installed. Run 'uv sync' in the project folder.")
    logging.disable_progress_bar()                # no progress bar while reading the weights from disk
    print(f"[loading {OPEN_MODEL}]")
    tok = AutoTokenizer.from_pretrained(OPEN_MODEL)
    model = AutoModelForCausalLM.from_pretrained(OPEN_MODEL, dtype=torch.float32)
    model.eval()
    return tok, model


def open_template(tok, instruction):
    """The open model's own template. It is stored with its tokenizer."""
    messages = [{"role": "user", "content": instruction}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def ask_open(model, tok, instruction, max_new_tokens=30):
    """The loop from our ask(). Only the names differ: its template, its
    tokenizer, its end token. max_new_tokens stops a long answer early."""
    idx = tok(open_template(tok, instruction), return_tensors="pt").input_ids
    start = idx.shape[1]
    while idx.shape[1] - start < max_new_tokens:
        logits = model(idx).logits
        next_id = logits[0, -1].argmax().item()   # the top-scoring token
        if next_id == tok.eos_token_id:
            break
        idx = torch.cat([idx, torch.tensor([[next_id]])], dim=1)
    return tok.decode(idx[0, start:].tolist())


@torch.no_grad()
def top_tokens(model, tok, text, k=5):
    """The k most likely next tokens after text, with their probabilities."""
    idx = tok(text, return_tensors="pt").input_ids
    probs = F.softmax(model(idx).logits[0, -1], dim=-1)
    best = torch.topk(probs, k)
    return [(tok.decode([i]), p) for i, p in zip(best.indices.tolist(), best.values.tolist())]


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")      # the model may write a character this console cannot show
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask", default=None, help="one instruction to give the open model")
    parser.add_argument("--chat", action="store_true", help="keep asking until you press Enter on an empty line")
    args = parser.parse_args()

    tok, model = load_open_model()

    if args.ask is not None:
        print(ask_open(model, tok, args.ask, max_new_tokens=60))
        sys.exit()

    if args.chat:
        print("Ask the open model anything. It does not remember earlier questions.")
        print("Press Enter on an empty line to stop.")
        while True:
            instruction = input("\nyou:     ").strip()
            if not instruction:
                break
            print("SmolLM2: " + ask_open(model, tok, instruction, max_new_tokens=60))
        sys.exit()

    print("\n1. The same settings, bigger numbers")
    our_tok, our_model = ours.load_instruct()
    n_ours = sum(p.numel() for p in our_model.parameters())
    n_open = sum(p.numel() for p in model.parameters())
    c = model.config
    print(f"  {'model':<16}{'vocab':>8}{'context':>9}{'n_embd':>8}{'heads':>7}{'blocks':>8}{'parameters':>14}")
    print(f"  {'ours':<16}{our_tok.vocab_size:>8,}{gpt.block_size:>9,}{gpt.n_embd:>8,}"
          f"{gpt.n_head:>7}{gpt.n_layer:>8}{n_ours:>14,}")
    print(f"  {'SmolLM2-135M':<16}{c.vocab_size:>8,}{c.max_position_embeddings:>9,}{c.hidden_size:>8,}"
          f"{c.num_attention_heads:>7}{c.num_hidden_layers:>8}{n_open:>14,}")
    print(f"  {n_open / n_ours:,.0f} times our parameters. Its tokens are pieces of words (BPE, Part 1 step 2),")
    print("  ours are single characters.")

    print("\n2. The same idea of a template")
    instruction = "What is the capital of France?"
    text = open_template(tok, instruction)
    print("  ours:")
    print("    " + ours.template(instruction))
    print("  SmolLM2:")
    for line in text.splitlines():
        print("    " + line)
    ids = tok(text).input_ids
    print(f"  Its markers are <|im_start|> and <|im_end|>. Each is one token: "
          f"{len(text)} characters, {len(ids)} tokens.")
    print("  It also starts with a 'system' message, a standing instruction that comes before the user's.")

    print("\n3. It predicts the next token")
    for shown, text_so_far in [("right after the template", text),
                               ("after it has written 'The capital of France is'", text + "The capital of France is")]:
        print(f"  most likely next tokens {shown}:")
        for piece, p in top_tokens(model, tok, text_so_far):
            print(f"    {piece!r:<12}{100 * p:5.1f}%")

    print("\n4. Our loop runs it")
    for instruction in ["What is the capital of France?", "Write one sentence about the sea."]:
        print(f"  {instruction!r}")
        print(f"    -> {ask_open(model, tok, instruction)!r}")
    print("\nNobody taught it these two instructions one by one. It was trained on far more")
    print("text than ours, then fine-tuned on a wide mix of instructions. Step 7 puts the")
    print("two models side by side.")
