"""Tiny beginner demo for the MiniGPT project.

Run this before `train.py` if the full project feels confusing:

    python3 learn_step_by_step.py

This file does not save a real model. It uses a tiny sentence and prints the
steps that a GPT-style character model follows.
"""

import torch

from model import MiniGPT


TEXT = "hello mini gpt. hello mini gpt.\n"


def main() -> None:
    torch.manual_seed(0)

    # Step 1: collect every character the model is allowed to know.
    chars = sorted(set(TEXT))

    # Step 2: build two dictionaries:
    # stoi: character -> number
    # itos: number -> character
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}

    def encode(text: str) -> list[int]:
        return [stoi[ch] for ch in text]

    def decode(ids: list[int]) -> str:
        return "".join(itos[i] for i in ids)

    encoded = torch.tensor([encode(TEXT)], dtype=torch.long)

    print("Original text:")
    print(repr(TEXT))
    print()
    print("Vocabulary:")
    print(chars)
    print()
    print("Encoded text:")
    print(encoded)
    print()

    # The model reads every character except the last one.
    x = encoded[:, :-1]

    # The answer is the same text shifted one character to the left.
    y = encoded[:, 1:]

    print("Training input x shape:", tuple(x.shape))
    print("Training target y shape:", tuple(y.shape))
    print("First input characters: ", decode(x[0, :8].tolist()))
    print("First target characters:", decode(y[0, :8].tolist()))
    print()

    model = MiniGPT(
        vocab_size=len(chars),
        block_size=x.size(1),
        n_embd=32,
        n_head=4,
        n_layer=1,
        dropout=0.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    logits, loss = model(x, y)
    print("Model output logits shape:", tuple(logits.shape))
    print("Starting loss:", round(loss.item(), 4))
    print()

    for step in range(20):
        logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step in [0, 4, 9, 19]:
            print(f"step {step + 1:02d} loss: {loss.item():.4f}")

    model.eval()
    start = torch.tensor([encode("hello")], dtype=torch.long)
    output = model.generate(
        start,
        max_new_tokens=20,
        temperature=0.8,
        top_k=5,
    )

    print()
    print("Generated text after tiny training:")
    print(repr(decode(output[0].tolist())))


if __name__ == "__main__":
    main()
