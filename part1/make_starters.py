"""Rebuild the starter files in part1/starter/ from the finished files in part1/catchup/.

A starter file is the finished file with a few key lines taken out and a
TYPE HERE marker left in their place. Run this to get clean starter files
again after you have typed into them.

Run:  uv run python part1/make_starters.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAR = "# " + "=" * 70

# file -> list of (first line of the gap, last line of the gap, what to type)
GAPS = {
    "step1_count_pairs.py": [
        ("counts = defaultdict(Counter)", "    counts[a][b] += 1",
         "count which character follows which"),
    ],
    "step2_tokenizer.py": [
        ("    def encode(self, s):", '        return "".join(self.itos[i] for i in ids)',
         "encode (text to numbers) and decode (numbers to text)"),
    ],
    "step3_embeddings.py": [
        ("    token_emb = nn.Embedding(", "    pos_emb = nn.Embedding(",
         "the token embedding table and the position embedding table"),
        ("    e = token_emb(x)", "    h = e + p",
         "look up both for the batch x, and add them"),
    ],
    "step4_attention.py": [
        ("        scores = q @ k.transpose(-2, -1)", "        out = weights @ v",
         "the four steps we did by hand (plus the scaling line)"),
    ],
}


def make_starter(name, gaps):
    lines = (HERE / "catchup" / name).read_text(encoding="utf-8").split("\n")
    for first, last, what in gaps:
        start = next(i for i, line in enumerate(lines) if line.startswith(first))
        end = next(i for i in range(start, len(lines)) if lines[i].startswith(last))
        indent = " " * (len(lines[start]) - len(lines[start].lstrip()))
        typed = sum(1 for line in lines[start:end + 1] if line.strip())
        lines[start:end + 1] = [
            indent + BAR,
            f"{indent}# TYPE HERE ({typed} lines): {what}",
            indent + BAR,
        ]
    text = "\n".join(lines)
    text = text.replace("part1/catchup/" + name, "part1/starter/" + name)
    text = text.replace(
        '"""Step',
        '"""STARTER FILE. Find TYPE HERE and type the missing lines with me.\n'
        f"The finished version is part1/catchup/{name}.\n\nStep",
        1,
    )
    (HERE / "starter").mkdir(exist_ok=True)
    (HERE / "starter" / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"part1/starter/{name}: {len(gaps)} gap(s)")


for name, gaps in GAPS.items():
    make_starter(name, gaps)
print("Starter files are clean again.")
