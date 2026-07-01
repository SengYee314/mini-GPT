# Mini GPT From Scratch

This folder is a tiny GPT learning project.

It is not ChatGPT. It is a small character-level model. That means it learns text one character at a time:

```text
hello
```

becomes something like:

```text
h -> e -> l -> l -> o
```

The model's job is simple:

```text
given the previous characters, predict the next character
```

## Start Here

If you feel lost, run this file first:

```bash
cd mini-GPT
python3 learn_step_by_step.py
```

That script prints the beginner version of the whole idea:

1. Text becomes characters.
2. Characters become numbers.
3. Numbers go into the model.
4. The model predicts the next character.
5. Training makes the prediction less wrong.

After that, read the files in this order:

```text
1. learn_step_by_step.py  tiny learning demo
2. model.py               the GPT model itself
3. train.py               trains the model on a text file
4. generate.py            uses the trained model to write text
```

## Big Picture

There are only four main ideas in this project.

### 1. Text must become numbers

Neural networks do not understand raw letters. So this project builds a small vocabulary.

Example:

```python
chars = [" ", "e", "h", "l", "o"]
stoi = {" ": 0, "e": 1, "h": 2, "l": 3, "o": 4}
```

Then:

```text
"hello" -> [2, 1, 3, 3, 4]
```

`stoi` means "string to integer".

`itos` means "integer to string".

### 2. Training means next-character prediction

For the text:

```text
hello
```

The input is:

```text
h e l l
```

The target answer is:

```text
e l l o
```

So the model sees `h` and should predict `e`.

Then it sees `he` and should predict `l`.

Then it sees `hel` and should predict `l`.

This is why GPT-style models are called language models.

### 3. The model learns from loss

`loss` is a number that says how wrong the model is.

High loss means bad predictions.

Lower loss means better predictions.

During training, PyTorch changes the model weights to lower the loss.

### 4. Generation repeats prediction

When generating text, the model does this:

```text
start with prompt
predict one character
add it to the prompt
predict another character
repeat
```

That is what `generate.py` does.

## Install

From this folder:

```bash
cd mini-GPT
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If PyTorch install fails, use the official selector:

```text
https://pytorch.org/get-started/locally/
```

## Get Starter Data

Download Tiny Shakespeare:

```bash
python3 download_data.py
```

This creates:

```text
data/tiny_shakespeare.txt
```

## Train The Model

Start with a small training run:

```bash
python3 train.py --max-iters 200 --eval-interval 50 --eval-iters 10
```

This saves a checkpoint here:

```text
checkpoints/mini_gpt.pt
```

A checkpoint is just the saved trained model.

If you want a better result and do not mind waiting:

```bash
python3 train.py --max-iters 3000
```

## Generate Text

After training:

```bash
python3 generate.py --prompt "KING:" --max-new-tokens 300
```

Try another prompt:

```bash
python3 generate.py --prompt "Once upon a time" --max-new-tokens 300
```

If you get an error about unknown characters, it means your prompt has a character that was not in the training text.

## Train On Your Own Text

Create a plain text file:

```text
data/my_text.txt
```

Then train with:

```bash
python3 train.py --data data/my_text.txt --max-iters 1000
```

Use a few thousand characters at minimum. One sentence is too small for this trainer. The model would mostly memorize it instead of learning a pattern.

## Important Settings

`--max-iters`

How many training steps to run. Bigger usually learns more but takes longer.

`--block-size`

How many previous characters the model can look at.

`--batch-size`

How many examples the model trains on at once.

`--n-embd`

Size of each character vector inside the model.

`--n-head`

How many attention heads each Transformer block uses.

`--n-layer`

How many Transformer blocks are stacked.

`--temperature`

Used during generation. Lower is safer and more repetitive. Higher is more random.

## File Map

`learn_step_by_step.py`

Small demo script. Run this first.

`model.py`

Defines the neural network: embeddings, attention, feed-forward layers, and text generation.

`train.py`

Loads text, turns it into numbers, trains the model, and saves a checkpoint.

`generate.py`

Loads a checkpoint and generates new text from a prompt.

`download_data.py`

Downloads the Tiny Shakespeare starter dataset.

`requirements.txt`

Python packages needed by this project.

## Common Problems

### I do not know where to start

Run:

```bash
python3 learn_step_by_step.py
```

Then read `model.py` from top to bottom.

### The output looks weird

That is normal for a tiny model, especially after a short training run. Train longer or use more data.

### My own sentence does not work

One sentence is too little. Put many sentences into one `.txt` file.

### The loss is not zero

That is normal. You mainly want to see it go down over time.
