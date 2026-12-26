# Build your own LLM

Weekend webinar, two parts. We build a tiny GPT one part at a time and watch
it learn. It works the same way as the large models. It is small, so it will
not answer your questions. Part 2 takes the same skills to a real open model.

- Part 1 (Sat 26 Dec 2026, 7:30 to 10:00 pm IST): next-token prediction, tokenizer, embeddings,
  attention, transformer block, training, generation.
- Part 2 (recorded session, link to follow): teach it to follow instructions, compare with a small
  open model.

## Setup (do this before the webinar)

New here? Read `PRIMER.md` first. It is one page.

1. Install uv: https://docs.astral.sh/uv/getting-started/installation/
2. In this folder:

       uv sync
       uv run python part1/check_setup.py

`uv sync` downloads CPU-only PyTorch. No GPU and no API key are needed.

Before Part 2, run both again. Part 2 adds one library, and its check
downloads the small open model (about 270 MB, the first time only):

       uv sync
       uv run python part2/check_setup.py

If you are on a laptop, plug it in. On battery, training can be several times
slower.

## Part 1 files

You do not type pages of code. For steps 1 to 4 there is a starter file in
`part1/starter/`. Most of it is written. The few lines that carry the idea
are missing, marked `TYPE HERE`, and we type those together: about twenty
lines in the whole evening. Steps 5 to 8 we read and run.

Run a starter file with `uv run python part1/starter/<file>`. To get clean
starter files again, run `uv run python part1/make_starters.py`.

If you fall behind, run the catch-up file for that step and carry on. Every
catch-up file is the finished version and runs on its own.

| Time | Step | Catch-up file |
|------|------|---------------|
| 0:00 | Opening and setup check | |
| 0:05 | Predict the next letter by counting pairs | `part1/catchup/step1_count_pairs.py` |
| 0:20 | Tokenizer | `part1/catchup/step2_tokenizer.py` |
| 0:40 | Embeddings and position | `part1/catchup/step3_embeddings.py` |
| 0:55 | Attention by hand, then in code | `step4a_attention_by_hand.py`, `step4_attention.py` |
| 1:25 | Break | |
| 1:30 | Transformer block, count the parameters | `part1/catchup/step5_transformer_block.py` |
| 1:45 | Training | `part1/catchup/step6_train.py` |
| 2:05 | Generation: temperature and top-k | `part1/catchup/step7_generate.py` |
| 2:17 | The scale gap, and what Part 2 starts from | `part1/catchup/step8_scale_gap.py` |
| 2:25 | Questions | |

Run any of them with `uv run python part1/catchup/<file>`.

## Part 2 files

In Part 2 you type a second file, `myinstruct.py`, from empty. Save it in
`part2/catchup/`, next to the catch-up files, so that it finds the Part 1
program and the data. Part 2 does not retype the model: every file starts by
importing the finished Part 1 program, `part1/catchup/step7_generate.py`.
Steps 1 to 5 each run on their own. Steps 6, 7 and 8 import step 5.

| Time | Step | Catch-up file |
|------|------|---------------|
| 0:00 | Recap of Part 1 | |
| 0:05 | The Part 1 model does not answer, it continues | `part2/catchup/step1_base_model.py` |
| 0:15 | Instruction data and the template | `part2/catchup/step2_instruction_data.py` |
| 0:35 | Special tokens in the tokenizer and the model | `part2/catchup/step3_special_tokens.py` |
| 0:55 | Fine-tuning | `part2/catchup/step4_finetune.py` |
| 1:20 | Break | |
| 1:25 | Ask it: unseen phrases, then instructions it was never taught | `part2/catchup/step5_ask.py` |
| 1:40 | A small open model, and a chat with it | `part2/catchup/step6_open_model.py` |
| 1:55 | Side by side | `part2/catchup/step7_compare.py` |
| 2:03 | Fine-tune the open model on our five instructions | `part2/catchup/step8_finetune_open_model.py` |
| 2:17 | The whole picture: pre-training, fine-tuning, scale | |
| 2:25 | Questions | |

Run any of them with `uv run python part2/catchup/<file>`.

The instructions we teach are five small text tasks on Shakespeare phrases:
`In capitals:`, `Backwards:`, `First word of:`, `Last word of:` and
`Count the words:`. To add your own, add one line to `TASKS` and fine-tune
again.

The open model is SmolLM2-135M-Instruct from Hugging Face (Apache 2.0
licence): https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct

## See it write

Open `visual/how_the_model_writes.html` in a browser (double-click it). It is
a recording of our model writing 16 characters. Step through it to see the
tokens, the attention, the score of every possible next character, and the
one it picked. Move the temperature slider to see the scores change.

To record your own model, with your own starting text:

       uv run python visual/record_trace.py --prompt "KING RICHARD:\nI am"

Then reload the page.

## Other folders

- `data/tinyshakespeare.txt` - training text, about 1.1 million characters of
  Shakespeare (public domain), from https://github.com/karpathy/char-rnn
- `checkpoints/pretrained/tinygpt.pt` - a trained model for slow laptops.
  `step7_generate.py` uses it when you have no checkpoint of your own.
- `checkpoints/pretrained/tinygpt_instruct.pt` - the same model after the
  Part 2 fine-tuning. `step5_ask.py` uses it when you have no fine-tuned
  checkpoint of your own.
- `dry-runs/` - logs of real training runs, with the machine they ran on.
- `runs/` - logs of your own training runs.
