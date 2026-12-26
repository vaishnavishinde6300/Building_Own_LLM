"""Record what happens inside our model while it writes, one character at a time.

It writes visual/trace.js. Open visual/how_the_model_writes.html in a browser
to step through the recording.

For every new character it saves: the text so far, the first numbers of the
last token's vector, how much the last character attends to the 14 characters
before it (last block, average of the heads), the score of every possible
next character, and the character that was picked.

Run:  uv run python visual/record_trace.py
      uv run python visual/record_trace.py --prompt "KING RICHARD:" --characters 24
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "part1" / "catchup"))

import torch

import step7_generate as gpt       # the complete Part 1 program

LOOK_BACK = 14                     # how many earlier characters the page shows

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="First Citizen:\nWe are", help="text to continue")
    parser.add_argument("--characters", type=int, default=16, help="how many characters to record")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=22)
    args = parser.parse_args()
    args.prompt = args.prompt.replace("\\n", "\n")      # typing \n on the command line means a new line
    if len(args.prompt) < LOOK_BACK:
        sys.exit(f"The prompt must be at least {LOOK_BACK} characters long.")

    tok, model = gpt.load_checkpoint()
    unknown = sorted(set(args.prompt) - set(tok.chars))
    if unknown:
        sys.exit(f"The model has never seen these characters: {unknown}. Use letters and simple punctuation.")
    model.eval()
    torch.manual_seed(args.seed)
    ids = tok.encode(args.prompt)
    steps = []
    with torch.no_grad():
        for _ in range(args.characters):
            idx = torch.tensor([ids[-gpt.block_size:]])
            T = idx.shape[1]
            x = model.token_emb(idx) + model.pos_emb(torch.arange(T))     # embeddings + position
            vector = x[0, -1, :4].tolist()
            for number, block in enumerate(model.blocks):
                if number == len(model.blocks) - 1:                        # attention in the last block
                    h = block.ln1(x)
                    weights = [head(h, return_weights=True)[1][0, -1] for head in block.attn.heads]
                    attention = torch.stack(weights).mean(0)
                x = block(x)
            logits = model.head(model.ln_f(x))[0, -1]                      # a score for every token
            probs = torch.softmax(logits / args.temperature, dim=-1)
            pick = torch.multinomial(probs, 1).item()                      # pick the next token
            steps.append({
                "text": tok.decode(ids),
                "emb": [round(v, 2) for v in vector],
                "att": [round(v, 3) for v in attention[-LOOK_BACK:].tolist()],
                "attChars": tok.decode(ids[-LOOK_BACK:]),
                "logits": [round(v, 2) for v in logits.tolist()],
                "pick": pick,
            })
            ids.append(pick)

    trace = {"chars": "".join(tok.chars), "temperature": args.temperature, "seed": args.seed,
             "vectorSize": gpt.n_embd, "blocks": gpt.n_layer, "heads": gpt.n_head, "steps": steps}
    out = HERE / "trace.js"
    out.write_text("const TRACE = " + json.dumps(trace, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"the model wrote: {tok.decode(ids)!r}")
    print(f"saved {out}")
    print("Open visual/how_the_model_writes.html in a browser.")
