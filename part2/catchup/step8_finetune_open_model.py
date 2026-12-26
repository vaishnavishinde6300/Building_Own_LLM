"""Step 8 (2:03). Fine-tune the real one.

In step 7 the open model failed all five of our instructions. It has never
been shown them. So we show it: the same examples we used for our own model,
only a tenth as many, and the same three lines in the training loop.

This is how most teams build their own LLM. They do not pre-train. They take
an open pre-trained model and fine-tune it on their own examples.

New in this step: encode_open, get_open_batch, score, finetune_open.

To keep it light on a laptop we train only the last 8 of the model's 30
blocks and leave the rest as it is. It takes about five minutes.

Run:  uv run python part2/catchup/step8_finetune_open_model.py
      uv run python part2/catchup/step8_finetune_open_model.py --time    (time 5 steps and stop)
      uv run python part2/catchup/step8_finetune_open_model.py --steps 120 --blocks 4    (a quick, weaker run)
"""
import argparse
import os
import platform
import random
import sys
import time

import torch

import step6_open_model as open_   # the open model: load_open_model, open_template, ask_open
from step6_open_model import ours  # the complete Part 2 program for our model
from step5_ask import gpt          # the complete Part 1 program

# ---------------------------------------------------------------- settings
n_train = 2000           # training examples (our own model needed 20,000)
n_test = 25              # test examples for the score at the end
train_last_blocks = 8    # how many of the model's 30 blocks we adjust
batch_size = 4           # examples per training step
max_steps = 600          # fine-tuning steps
learning_rate = 2e-4
sample_every = 150       # print some answers this often
seed = 1337

IGNORE = -100            # PyTorch's loss skips every position whose target is -100

# Two instructions we do not train on. Does it still know them afterwards?
GENERAL = ["What is the capital of France?", "Write one sentence about the sea."]


# ---------------------------------------------------------------- data
def encode_open(tok, instruction, answer):
    """One example in the open model's own template. As in step 3, the loss
    looks only at the answer: every other target is IGNORE."""
    prompt = open_.open_template(tok, instruction)
    prompt_ids = tok(prompt).input_ids
    answer_ids = tok(answer + tok.eos_token, add_special_tokens=False).input_ids
    ids = prompt_ids + answer_ids
    targets = [IGNORE] * len(prompt_ids) + answer_ids
    return ids, targets


def get_open_batch(tok, examples, rng):
    """A few random examples, padded on the right to the same length."""
    rows = [encode_open(tok, *rng.choice(examples)) for _ in range(batch_size)]
    longest = max(len(ids) for ids, _ in rows)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    x = torch.full((batch_size, longest), pad, dtype=torch.long)
    y = torch.full((batch_size, longest), IGNORE, dtype=torch.long)
    mask = torch.zeros((batch_size, longest), dtype=torch.long)
    for i, (ids, targets) in enumerate(rows):
        x[i, :len(ids)] = torch.tensor(ids)
        y[i, :len(ids)] = torch.tensor(targets)
        mask[i, :len(ids)] = 1
    return x, y, mask


# ---------------------------------------------------------------- asking
def answer_of(model, tok, instruction, max_new_tokens=24):
    model.eval()
    text = open_.ask_open(model, tok, instruction, max_new_tokens=max_new_tokens)
    model.train()
    return text.strip()


def show(log, model, tok, examples):
    for instruction, answer in examples:
        got = answer_of(model, tok, instruction)
        log(f"  {instruction!r} -> {got!r}   ({'right' if got == answer else 'wrong'}, "
            f"right answer: {answer!r})")
    for instruction in GENERAL:
        log(f"  {instruction!r} -> {answer_of(model, tok, instruction, max_new_tokens=30)!r}")


def score(model, tok, examples):
    """Ask every test instruction. An answer counts only if it is exactly right."""
    right = {task: 0 for task in ours.TASKS}
    total = {task: 0 for task in ours.TASKS}
    for instruction, answer in examples:
        task = next(t for t in ours.TASKS if instruction.startswith(t))
        total[task] += 1
        right[task] += answer_of(model, tok, instruction) == answer
    return right, total


# ---------------------------------------------------------------- fine-tuning
def finetune_open(time_only=False):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    train_examples, test_examples = ours.load_examples()
    train_examples = train_examples[:n_train]
    # one test example of each kind to watch, as in step 7
    watch = [[e for e in test_examples if e[0].startswith(task)][1] for task in ours.TASKS]

    tok, model = open_.load_open_model()

    # Freeze everything, then let the last few blocks learn.
    for p in model.parameters():
        p.requires_grad = False
    blocks = model.model.layers
    for block in blocks[-train_last_blocks:]:
        for p in block.parameters():
            p.requires_grad = True
    learning = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(learning, lr=learning_rate)
    model.train()

    run_dir = gpt.ROOT / "runs"
    run_dir.mkdir(exist_ok=True)
    log_file = open(run_dir / f"finetune_open_{time.strftime('%Y%m%d_%H%M%S')}.log", "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"machine:    {platform.platform()}")
    log(f"processor:  {platform.processor() or platform.machine()}, "
        f"{os.cpu_count()} logical cores, torch uses {torch.get_num_threads()} threads")
    log(f"software:   python {platform.python_version()}, torch {torch.__version__}")
    log(f"model:      {open_.OPEN_MODEL}, {sum(p.numel() for p in model.parameters()):,} parameters")
    log(f"learning:   the last {train_last_blocks} of {len(blocks)} blocks, "
        f"{sum(p.numel() for p in learning):,} parameters")
    log(f"data:       {len(train_examples):,} training examples, {n_test} test examples")
    log(f"training:   {max_steps} steps, batch {batch_size}, learning rate {learning_rate}")

    if time_only:
        start = time.time()
        for _ in range(5):
            x, y, mask = get_open_batch(tok, train_examples, rng)
            loss = model(input_ids=x, attention_mask=mask, labels=y).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        per_step = (time.time() - start) / 5
        log(f"\n{per_step:.1f} s per step  ->  about {per_step * max_steps / 60:.0f} minutes "
            f"for {max_steps} steps, plus the answers before and after")
        log_file.close()
        return

    log("\nBefore fine-tuning")
    show(log, model, tok, watch)
    log()

    start = time.time()
    recent = []
    for step in range(1, max_steps + 1):
        x, y, mask = get_open_batch(tok, train_examples, rng)
        loss = model(input_ids=x, attention_mask=mask, labels=y).loss   # 1. predict, and measure how wrong
        optimizer.zero_grad()
        loss.backward()                                                 # 2. which way to nudge
        optimizer.step()                                                # 3. nudge
        recent.append(loss.item())
        if step % 10 == 0:
            log(f"step {step:4d} | train loss {sum(recent) / len(recent):.3f} | {time.time() - start:5.0f} s")
            recent = []
        if step % sample_every == 0 and step < max_steps:
            log("--- answers ---")
            show(log, model, tok, watch[:2])
            log("---------------")
    log(f"\nfine-tuning time: {time.time() - start:.0f} s")

    log("\nAfter fine-tuning")
    show(log, model, tok, watch)

    log(f"\nThe taught instructions, on {n_test} phrases the training never saw")
    right, total = score(model, tok, test_examples[:n_test])
    for task in ours.TASKS:
        log(f"  {task:<18}{right[task]:>3} of {total[task]:<3} right")
    log(f"  {'all':<18}{sum(right.values()):>3} of {sum(total.values()):<3} right")
    log_file.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")      # the model may write a character this console cannot show
    parser = argparse.ArgumentParser()
    parser.add_argument("--time", action="store_true", help="time 5 steps and stop")
    parser.add_argument("--steps", type=int, default=max_steps, help="fine-tuning steps")
    parser.add_argument("--blocks", type=int, default=train_last_blocks, help="how many of the last blocks learn")
    parser.add_argument("--lr", type=float, default=learning_rate, help="learning rate")
    parser.add_argument("--examples", type=int, default=n_train, help="training examples")
    args = parser.parse_args()
    max_steps, train_last_blocks, learning_rate, n_train = args.steps, args.blocks, args.lr, args.examples
    sample_every = max(40, max_steps // 4)
    finetune_open(time_only=args.time)
