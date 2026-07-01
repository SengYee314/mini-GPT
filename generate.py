from argparse import ArgumentParser
from pathlib import Path

import torch

from model import MiniGPT
from train import pick_device


def main() -> None:
    parser = ArgumentParser(description="Generate text from a trained MiniGPT checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/mini_gpt.pt", help="saved model file")
    parser.add_argument("--prompt", default="\n", help="text the model starts from")
    parser.add_argument("--max-new-tokens", type=int, default=500, help="characters to generate")
    parser.add_argument("--temperature", type=float, default=0.9, help="lower is safer, higher is random")
    parser.add_argument("--top-k", type=int, default=None, help="only sample from the top k choices")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    args = parser.parse_args()

    device = pick_device(args.device)
    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"{checkpoint_path} not found. Train first with `python3 train.py`."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # The checkpoint remembers the exact characters seen during training.
    chars = checkpoint["chars"]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    # The prompt can only use characters that existed in the training data.
    unknown = sorted(set(args.prompt) - set(stoi))
    if unknown:
        joined = "".join(unknown)
        raise ValueError(f"Prompt has characters not seen during training: {joined!r}")

    # Rebuild the model with the saved settings, then load the learned weights.
    model = MiniGPT(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    def encode(s: str) -> list[int]:
        return [stoi[ch] for ch in s]

    def decode(ids: list[int]) -> str:
        return "".join(itos[i] for i in ids)

    # Turn the prompt into token IDs, generate more IDs, then turn them back into text.
    start = torch.tensor([encode(args.prompt)], dtype=torch.long, device=device)
    output = model.generate(
        start,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(decode(output[0].tolist()))


if __name__ == "__main__":
    main()
