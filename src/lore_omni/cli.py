"""``lore-omni`` command-line entry point."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from . import __version__


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lore-omni", description="LoRe streaming KV memory for vLLM-Omni")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("info", help="print package and runtime information as JSON")
    args = parser.parse_args(argv)
    if args.command == "info":
        import torch

        print(
            json.dumps(
                {
                    "lore_omni": __version__,
                    "torch": torch.__version__,
                    "cuda_available": torch.cuda.is_available(),
                    "device": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                },
                indent=2,
            )
        )
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
