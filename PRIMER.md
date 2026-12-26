# Build your own LLM: read this before the session

Hello, I'm Ajit. This page takes five minutes to read and the setup takes
about fifteen. Please do both before we meet, so that in the session we spend our
time building, not installing.

- **Part 1:** Saturday 26 Dec 2026, 7:30 to 10:00 pm IST. We build a tiny GPT and train it.
- **Part 2:** Recorded session, link to follow. We teach it to follow instructions and put it next to a small open model.

## What we will do

You have used LLMs through an app or an API. In these two parts we open
the box. We add one part at a time, and you type the key lines yourself, until
we have a small GPT. Then we train it on your own laptop and watch it go from
random letters to lines that look like a Shakespeare play.

What you build in Part 1 is a real GPT, and it is small. It has read about a
million characters of Shakespeare and nothing else, so it will not answer your
questions. But it works the same way as the ones that do: the same parts, in
the same order. Once you have built the small one, the large ones stop being a
mystery. In Part 2 we take the same skills to a real open model and fine-tune
it.

> "What I cannot create, I do not understand." - Richard Feynman

## What you need

- A laptop with a charger. No GPU. No API key. Nothing to pay for.
- Basic Python: variables, loops, functions. That is enough.
- You do not need the maths. Wherever there is arithmetic, we do it by hand first.

## Six words you will hear

| Word | What it means, in one line |
|------|----------------------------|
| Token | A small piece of text that the model sees as one number. |
| Embedding | A list of numbers that stands for one token. The model adjusts it while learning. |
| Context window | How many tokens the model can look back at. Ours is 64. |
| Parameter | One number the model can adjust. Ours has 816,705. |
| Loss | How wrong the model's guesses are. Lower is better. We watch it fall. |
| Temperature | How adventurous the model is when it picks the next token. |

You do not have to learn these now. By the end of Part 1 you will have built
each one.

## Set up your laptop

1. **Get the project.** Use the link in my invitation message: download the
   ZIP and unzip it, or `git clone` it.
2. **Install uv**, the tool that sets up Python for us.
   - Windows (PowerShell):
     `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - Mac or Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`

   Then close the terminal and open a new one.
3. **Plug in your laptop.** On battery, everything runs several times slower.
4. **Run these three commands** inside the project folder:

       uv sync
       uv run python part1/check_setup.py
       uv run python part2/check_setup.py

The downloads come to more than 500 MB, so use Wi-Fi. Each check ends with the
line `Setup is fine.` If you see that twice, you are ready.

Each check also tells you how many minutes training will take on your laptop.
If it says your laptop is slow, do not worry. The project includes a trained
model, and you will use that one while yours finishes.

## If something fails

Copy the full error message and send it to me before we start. Please do not
wait for the session. One person's install problem at 7:35 pm costs everyone
ten minutes.

## On the day

Join five minutes early with the project folder open in your editor and a
terminal open in that folder. I will build every part in front of you. If you
fall behind, there is a finished file for every step, so you can never get
lost for long.

See you in the session.

Ajit
