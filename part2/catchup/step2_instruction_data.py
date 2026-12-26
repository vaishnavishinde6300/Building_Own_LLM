"""Step 2 (0:15). Instruction data: examples of an instruction and its answer.

The model learned Shakespeare by predicting the next token of Shakespeare.
It will learn to follow instructions the same way: by predicting the next
token of examples where an instruction is followed by the right answer.
So the work in this step is writing the examples.

New in this step: TASKS, random_phrase, make_examples, template.

Each example is written in one fixed shape, the template:

    <|user|>In capitals: my good lord<|assistant|>MY GOOD LORD<|end|>

<|user|> marks where the instruction starts, <|assistant|> where the answer
starts, <|end|> where the answer stops. Step 3 turns the three markers into
tokens.

Run:  uv run python part2/catchup/step2_instruction_data.py
"""
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "part1" / "catchup"))
import step7_generate as gpt       # the complete Part 1 program

# ---------------------------------------------------------------- settings
n_train = 20000          # training examples
n_test = 500             # test examples, built from phrases the training never saw
max_phrase = 20          # longest phrase, in characters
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


if __name__ == "__main__":
    train_examples, test_examples = load_examples()

    print("The instructions we will teach:")
    for task in TASKS:
        print(f"  {task}<phrase>")

    print("Python can work out the right answer to each of these, so we can make")
    print("thousands of examples and check the model's answers exactly.")

    print("\nTen training examples, in the template:")
    for instruction, answer in train_examples[:10]:
        print("  " + template(instruction, answer))

    print("\nWhat we will give the model when we want an answer:")
    print("  " + template(test_examples[0][0]))

    # every character is one token and each marker will be one token
    longest = max(len(i) + len(a) + 3 for i, a in train_examples + test_examples)
    print(f"\ntraining examples: {len(train_examples):,}")
    print(f"test examples:     {len(test_examples):,}  (phrases the training never saw)")
    print(f"longest example:   {longest} tokens  (the context window is {gpt.block_size})")
    assert longest <= gpt.block_size, "an example does not fit in the context window"
