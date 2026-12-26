"""Step 7 (1:55). Side by side: our model and the open model.

The same instructions go to both models. First the five instructions we
taught ours, on phrases it never saw. Then instructions nobody taught ours.

Both models run in the same kind of loop and both always take the
top-scoring token, so the same instruction gives the same answer every time.

Run:  uv run python part2/catchup/step7_compare.py
      uv run python part2/catchup/step7_compare.py --ask "Backwards: good night"
"""
import argparse
import sys

import step5_ask as ours                 # our model: template, ask, load_instruct
import step6_open_model as open_         # the open model: ask_open, load_open_model
from step5_ask import gpt                # the complete Part 1 program

# Instructions we never taught ours. They use only characters our model has tokens for.
NOT_TAUGHT = [
    "What is the capital of France?",
    "Write one sentence about the sea.",
    "Is fire hot or cold?",
    "Make it loud: my good lord",
]


def both(instruction, right_answer=None):
    print(f"  instruction:  {instruction!r}")
    if right_answer is not None:
        print(f"  right answer: {right_answer!r}")
    print(f"  ours:         {ours.problem_with(our_tok, instruction) or repr(ours.ask(our_model, our_tok, instruction))}")
    print(f"  SmolLM2:      {open_.ask_open(open_model, open_tok, instruction)!r}")
    print()


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")      # the open model may write a character this console cannot show
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask", default=None, help="one instruction to give both models")
    args = parser.parse_args()

    our_tok, our_model = ours.load_instruct()
    open_tok, open_model = open_.load_open_model()
    print()

    if args.ask is not None:
        both(args.ask)
        sys.exit()

    print("1. The five instructions we taught ours, on phrases it never saw\n")
    _, test_examples = ours.load_examples()
    for task in ours.TASKS:
        # the second test example of each kind (step 5 showed the first)
        instruction, answer = [e for e in test_examples if e[0].startswith(task)][1]
        both(instruction, answer)

    print("2. Instructions we never taught ours\n")
    for instruction in NOT_TAUGHT:
        both(instruction)

    n_ours = sum(p.numel() for p in our_model.parameters())
    n_open = sum(p.numel() for p in open_model.parameters())
    n_chars = len(gpt.DATA.read_text(encoding="utf-8"))
    print("3. What is different between them\n")
    print(f"  {'':<18}{'ours':<38}SmolLM2-135M-Instruct")
    print(f"  {'parameters':<18}{f'{n_ours:,}':<38}{n_open:,}")
    print(f"  {'pre-trained on':<18}{f'{n_chars:,} characters of Shakespeare':<38}"
          "2 trillion tokens of text and code (from its model card)")
    print(f"  {'then fine-tuned':<18}{f'{ours.n_train:,} examples of {len(ours.TASKS)} instructions':<38}"
          "conversations covering many kinds of instruction")
    print(f"  {'how it runs':<18}{'predict the next token, repeat':<38}predict the next token, repeat")
    print()
    print("Ours does what its examples showed and nothing else. The open model was shown")
    print("far more, so it attempts anything, and it still gets simple things wrong. The")
    print("large models you use every day are the same kind of machine with more parameters,")
    print("more text and more examples.")
