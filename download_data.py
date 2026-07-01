from argparse import ArgumentParser
from pathlib import Path
from urllib.request import urlretrieve


DEFAULT_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)


def main() -> None:
    parser = ArgumentParser(description="Download a starter text dataset.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Text file URL to download.")
    parser.add_argument(
        "--output",
        default="data/tiny_shakespeare.txt",
        help="Where to save the downloaded text.",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.url}")
    urlretrieve(args.url, output_path)
    size_kb = output_path.stat().st_size / 1024
    print(f"Saved {output_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
