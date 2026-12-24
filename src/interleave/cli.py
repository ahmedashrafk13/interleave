from __future__ import annotations

import argparse
from pathlib import Path

from interleave.config import EngineConfig


def main() -> None:
    parser = argparse.ArgumentParser(prog="interleave", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    tiny = commands.add_parser(
        "tiny-model", help="write a small random model for trying things out"
    )
    tiny.add_argument("path", type=Path)

    serve = commands.add_parser("serve", help="start the OpenAI-compatible server")
    serve.add_argument("model", type=Path, help="directory with a Qwen2 or Qwen3 checkpoint")
    serve.add_argument("--name", help="model name in the API (default: directory name)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--device", choices=["cuda", "cpu"])
    serve.add_argument("--dtype", choices=["fp16", "fp32"], help="default: whichever is faster")
    serve.add_argument("--quantization", choices=["none", "int8", "int4"], default="none")
    serve.add_argument(
        "--adapter", action="append", default=[], metavar="NAME=PATH", help="LoRA in PEFT format"
    )
    defaults = EngineConfig()
    serve.add_argument("--num-blocks", type=int, default=defaults.num_blocks)
    serve.add_argument("--block-size", type=int, default=defaults.block_size)
    serve.add_argument("--max-num-seqs", type=int, default=defaults.max_num_seqs)
    serve.add_argument("--max-tokens-per-step", type=int, default=defaults.max_tokens_per_step)
    serve.add_argument("--max-model-len", type=int, default=defaults.max_model_len)
    serve.add_argument("--max-waiting", type=int, default=defaults.max_waiting)
    serve.add_argument("--max-draft-tokens", type=int, default=defaults.max_draft_tokens)
    serve.add_argument("--policy", choices=["continuous", "static"], default=defaults.policy)
    serve.add_argument("--no-prefix-caching", action="store_true")
    args = parser.parse_args()

    if args.command == "tiny-model":
        from interleave.tiny import write_tiny_model

        print(f"wrote {write_tiny_model(args.path)}")
        return

    import torch
    import uvicorn

    from interleave.engine import Engine
    from interleave.server import create_app

    adapters = {}
    for entry in args.adapter:
        name, sep, path = entry.partition("=")
        if not sep:
            parser.error(f"--adapter expects NAME=PATH, got {entry!r}")
        adapters[name] = Path(path)
    config = EngineConfig(
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        max_num_seqs=args.max_num_seqs,
        max_tokens_per_step=args.max_tokens_per_step,
        max_model_len=args.max_model_len,
        max_waiting=args.max_waiting,
        prefix_caching=not args.no_prefix_caching,
        policy=args.policy,
        max_draft_tokens=args.max_draft_tokens,
    )
    engine = Engine.from_pretrained(
        args.model,
        config,
        args.device,
        dtype={"fp16": torch.float16, "fp32": torch.float32, None: None}[args.dtype],
        quantization=args.quantization,
        adapters=adapters,
    )
    app = create_app(engine, args.name or args.model.resolve().name)
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
