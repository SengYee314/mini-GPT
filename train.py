from argparse import ArgumentParser
from pathlib import Path

import torch

from model import MiniGPT, count_parameters


def pick_device(device_arg: str) -> torch.device:
    """Choose where PyTorch should run: GPU if available, otherwise CPU."""
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_text(path: Path) -> str:
    """Read the training text from disk."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python3 download_data.py` or pass --data path/to/file.txt"
        )
    text = path.read_text(encoding="utf-8")
    if len(text) < 1000:
        raise ValueError("Use a longer text file. A few thousand characters is a good minimum.")
    return text


def make_batch(data: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    """Make a random training batch.

    If a slice of text is "hello", the input is "hell" and the target is "ello".
    GPT learns by predicting the next token at every position.
    """
    starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, args, device):
    """Check the average loss without changing the model weights."""
    model.eval()
    losses = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        split_losses = torch.zeros(args.eval_iters)
        for i in range(args.eval_iters):
            xb, yb = make_batch(data, args.batch_size, args.block_size, device)
            _, loss = model(xb, yb)
            split_losses[i] = loss.item()
        losses[split] = split_losses.mean().item()
    model.train()
    return losses


def main() -> None:
    parser = ArgumentParser(description="Train a tiny GPT-style character model.")
    parser.add_argument("--data", default="data/tiny_shakespeare.txt", help="text file to train on")
    parser.add_argument("--out", default="checkpoints/mini_gpt.pt", help="where to save the model")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--seed", type=int, default=1337, help="makes random choices repeatable")
    parser.add_argument("--batch-size", type=int, default=64, help="examples per training step")
    parser.add_argument("--block-size", type=int, default=128, help="characters the model can look back at")
    parser.add_argument("--max-iters", type=int, default=3000, help="training steps")
    parser.add_argument("--eval-interval", type=int, default=300, help="how often to print loss")
    parser.add_argument("--eval-iters", type=int, default=100, help="batches used to estimate loss")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="optimizer step size")
    parser.add_argument("--n-embd", type=int, default=128, help="size of each character vector")
    parser.add_argument("--n-head", type=int, default=4, help="attention heads per block")
    parser.add_argument("--n-layer", type=int, default=4, help="number of Transformer blocks")
    parser.add_argument("--dropout", type=float, default=0.1, help="regularization during training")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    text = load_text(Path(args.data))

    if len(text) <= args.block_size + 1:
        raise ValueError(
            "Your text is too short for this block size. "
            "Use more text or lower --block-size."
        )

    # Character-level vocabulary:
    # chars is every unique character in the file.
    # stoi maps a character to a number, like "a" -> 3.
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}

    def encode(s: str) -> list[int]:
        return [stoi[ch] for ch in s]

    # Convert the whole text file into one long list of numbers.
    data = torch.tensor(encode(text), dtype=torch.long)

    # Use 90 percent for training and 10 percent for validation.
    # Validation text helps us notice if the model only memorizes the training text.
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    # Build the neural network.
    model = MiniGPT(
        vocab_size=len(chars),
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(f"device: {device}")
    print(f"characters in dataset: {len(text):,}")
    print(f"vocab size: {len(chars)}")
    print(f"parameters: {count_parameters(model):,}")

    best_val_loss = float("inf")
    for step in range(args.max_iters + 1):
        # Every eval_interval steps, print the loss and save the best model so far.
        if step % args.eval_interval == 0 or step == args.max_iters:
            losses = estimate_loss(model, train_data, val_data, args, device)
            print(
                f"step {step:5d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f}"
            )

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "chars": chars,
                        "config": {
                            "vocab_size": len(chars),
                            "block_size": args.block_size,
                            "n_embd": args.n_embd,
                            "n_head": args.n_head,
                            "n_layer": args.n_layer,
                            "dropout": args.dropout,
                        },
                        "best_val_loss": best_val_loss,
                    },
                    out_path,
                )
                print(f"saved checkpoint: {out_path}")

        # One normal training step:
        # 1. sample a batch
        # 2. ask the model to predict next characters
        # 3. backpropagate loss
        # 4. update model weights
        xb, yb = make_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print(f"done. best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
