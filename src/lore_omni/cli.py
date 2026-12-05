"""``lore-omni``: serve LoRe streaming video sessions, run the video demo, print runtime info.

::

    lore-omni serve Qwen/Qwen3-VL-4B-Instruct --port 8000 --window-pages 12
    lore-omni demo clip.mp4 --url http://127.0.0.1:8000 -q "What is the hand holding?@15" -q "Summarize the video."
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections.abc import Sequence
from typing import Any

from . import __version__

__all__ = ["build_parser", "engine_args", "main", "session_defaults"]

_SESSION_FIELDS = (
    ("policy", "default_policy"),
    ("window_pages", "window_pages"),
    ("max_page_tokens", "max_page_tokens"),
    ("archive_device", "archive_device"),
    ("key_rank", "key_rank"),
    ("value_rank", "value_rank"),
    ("excess_threshold", "excess_threshold"),
    ("drift_threshold", "drift_threshold"),
    ("top_k", "top_k"),
    ("token_budget", "token_budget"),
    ("resize_max_edge", "resize_max_edge"),
    ("max_tokens", "default_max_tokens"),
)
"""``session.config`` field <- ``argparse`` destination."""


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Shows a default only when it says something (not ``None``, ``False`` or an empty list)."""

    def _get_help_string(self, action: argparse.Action) -> str:
        text = action.help or ""
        if "default" in text or action.default in (None, False, [], argparse.SUPPRESS):
            return text
        return f"{text} (default: %(default)s)"


SERVE_EXAMPLES = """examples:
  lore-omni serve Qwen/Qwen3-VL-4B-Instruct
  lore-omni serve /models/Qwen3-VL-4B-Instruct --host 0.0.0.0 --port 8000 \\
      --gpu-memory-utilization 0.6 --window-pages 12 --max-page-tokens 96 --resize-max-edge 384
"""

DEMO_EXAMPLES = """examples:
  lore-omni demo clip.mp4 -q "What is the hand holding?@15" -q "Summarize the video."
  lore-omni demo clip.mp4 --url http://gpu-box:8000 --fps 1 --window-pages 4 --json run.json
"""


def _engine_arg(text: str) -> tuple[str, Any]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    try:
        parsed: Any = json.loads(value)
    except json.JSONDecodeError:
        parsed = value
    return key.strip().replace("-", "_"), parsed


def _add_session_options(parser: argparse.ArgumentParser, *, defaults: bool) -> None:
    """LoRe session options; ``serve`` sets server-wide defaults, ``demo`` overrides them per session."""

    def d(value: Any) -> Any:
        return value if defaults else None

    group = parser.add_argument_group(
        "LoRe session defaults" if defaults else "LoRe session (default: the server's settings)"
    )
    group.add_argument(
        "--default-policy" if defaults else "--policy",
        dest="default_policy",
        choices=("lore", "exact_archive", "window_only"),
        default=d("lore"),
        help="memory policy: LoRe low-rank archive, uncompressed archive, or window only",
    )
    group.add_argument("--window-pages", type=int, default=d(12), help="exact GPU window, in 2-frame units")
    group.add_argument(
        "--max-page-tokens", type=int, default=d(128), help="token slot of one unit; frames are fitted to it"
    )
    group.add_argument("--key-rank", type=int, default=d(8), help="shot-shared key basis rank")
    group.add_argument("--value-rank", type=int, default=d(16), help="shot-shared value basis rank")
    group.add_argument(
        "--excess-threshold", type=float, default=d(0.08), help="segmentation excess threshold tau"
    )
    group.add_argument("--drift-threshold", type=float, default=d(0.10), help="segmentation drift threshold")
    group.add_argument("--top-k", type=int, default=d(32), help="archived units retrieved per layer")
    group.add_argument("--token-budget", type=int, default=None, help="cap on retrieved tokens per layer")
    group.add_argument(
        "--archive-device", choices=("cpu", "cuda"), default=d("cpu"), help="archive placement"
    )
    group.add_argument(
        "--resize-max-edge",
        type=int,
        default=None,
        help="cap on the longest frame edge (pixels) before fitting",
    )
    if defaults:
        group.add_argument(
            "--default-max-tokens", type=int, default=64, help="max_tokens of queries that do not set it"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lore-omni",
        description="LoRe streaming KV memory for vLLM-Omni: serve, demo and inspect streaming video sessions.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    sub.add_parser("info", help="print package and runtime information as JSON")

    serve = sub.add_parser(
        "serve",
        help="serve a Qwen-VL model with LoRe streaming video sessions",
        description=(
            "Start a LoRe-enabled vLLM-Omni engine and serve WS /v1/video/chat/stream (vLLM-Omni's streaming "
            "video protocol), POST /v1/chat/completions, GET /health and /v1/lore/sessions[/{id}/stats]."
        ),
        epilog=SERVE_EXAMPLES,
        formatter_class=_HelpFormatter,
    )
    serve.add_argument("model", help="Qwen3-VL or Qwen2.5-VL checkpoint (Hugging Face id or local path)")
    net = serve.add_argument_group("server")
    net.add_argument("--host", default="127.0.0.1", help="bind address (0.0.0.0 to listen on all interfaces)")
    net.add_argument("--port", type=int, default=8000, help="listening port")
    net.add_argument(
        "--served-model-name", default=None, help="model name in the API (default: the model path)"
    )
    net.add_argument("--max-sessions", type=int, default=8, help="concurrent streaming sessions")
    net.add_argument("--idle-timeout", type=float, default=600.0, help="seconds without a client message")
    net.add_argument(
        "--log-level", default="info", choices=("debug", "info", "warning", "error"), help="log verbosity"
    )
    engine = serve.add_argument_group("engine")
    engine.add_argument("--max-model-len", type=int, default=8192, help="context length of one request")
    engine.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="GPU memory share of weights + paged KV cache",
    )
    engine.add_argument(
        "--max-num-seqs", type=int, default=None, help="concurrent requests (default: vLLM's)"
    )
    engine.add_argument("--dtype", default=None, help="model dtype (default: the checkpoint's)")
    engine.add_argument(
        "--engine-arg",
        dest="engine_args",
        action="append",
        type=_engine_arg,
        default=[],
        metavar="KEY=VALUE",
        help="any other AsyncOmni engine argument (VALUE parsed as JSON when possible); repeatable",
    )
    _add_session_options(serve, defaults=True)

    demo = sub.add_parser(
        "demo",
        help="stream a video file to a running server and ask questions",
        description=(
            "Stream a local video to `lore-omni serve` at --fps, ask each --question (QUESTION@SECONDS asks once "
            "the stream reaches SECONDS; otherwise at the end), print live segmentation / compression progress, "
            "streamed answers and a memory / latency summary."
        ),
        epilog=DEMO_EXAMPLES,
        formatter_class=_HelpFormatter,
    )
    demo.add_argument("video", help="video file (anything PyAV decodes)")
    demo.add_argument("--url", default="http://127.0.0.1:8000", help="server root or WebSocket endpoint URL")
    demo.add_argument("--fps", type=float, default=0.5, help="frames per second of video to stream")
    demo.add_argument(
        "-q",
        "--question",
        dest="questions",
        action="append",
        default=[],
        metavar="TEXT[@SECONDS]",
        help="question to ask (repeatable; without any, the video is described at the end)",
    )
    demo.add_argument("--max-tokens", type=int, default=64, help="answer length limit")
    demo.add_argument("--duration", type=float, default=None, help="stop streaming after this many seconds")
    demo.add_argument("--realtime", action="store_true", help="pace frames at their presentation times")
    demo.add_argument(
        "--send-max-edge", type=int, default=1024, help="downscale frames client-side before sending"
    )
    demo.add_argument(
        "--json", dest="json_path", default=None, metavar="PATH", help="also write the summary as JSON"
    )
    demo.add_argument("--quiet", action="store_true", help="print answers and the summary only")
    _add_session_options(demo, defaults=False)
    return parser


def session_defaults(args: argparse.Namespace) -> dict[str, Any]:
    """``session.config`` fields given on the command line (unset ones are omitted)."""
    values = {field: getattr(args, dest, None) for field, dest in _SESSION_FIELDS}
    return {field: value for field, value in values.items() if value is not None}


def engine_args(args: argparse.Namespace) -> dict[str, Any]:
    """``LoReOmniEngine.create`` keyword arguments of ``serve``."""
    result: dict[str, Any] = {
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }
    if args.max_num_seqs is not None:
        result["max_num_seqs"] = args.max_num_seqs
    if args.dtype is not None:
        result["dtype"] = args.dtype
    result.update(dict(args.engine_args))
    return result


def run_server(args: argparse.Namespace) -> int:
    import uvicorn

    from .serving.app import ServerSettings, create_app
    from .serving.stream import StreamSettings

    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    stream = StreamSettings(
        session_defaults=session_defaults(args),
        max_sessions=args.max_sessions,
        idle_timeout=args.idle_timeout,
    )
    settings = ServerSettings(served_model_name=args.served_model_name, stream=stream)
    kwargs = engine_args(args)

    async def create_engine():
        from .serving.engine import LoReOmniEngine

        return await LoReOmniEngine.create(args.model, **kwargs)

    app = create_app(create_engine, settings)
    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        lifespan="on",
        ws="websockets-sansio",
        ws_max_size=stream.max_frame_bytes + 2**16,
        timeout_graceful_shutdown=30,
    )
    server = uvicorn.Server(config)
    try:
        server.run()
    except KeyboardInterrupt:
        pass  # uvicorn re-raises a captured Ctrl-C once its graceful shutdown has completed
    return 0 if server.started else 1


def run_demo(args: argparse.Namespace) -> int:
    from .demo import DemoQuestion, parse_question, run_demo, write_json

    try:
        questions = [parse_question(q) for q in args.questions] or [
            DemoQuestion("Describe what happens in this video.")
        ]
    except ValueError as exc:
        print(f"lore-omni demo: {exc}", file=sys.stderr)
        return 2
    session = session_defaults(args)
    session.pop("max_tokens", None)
    try:
        summary = asyncio.run(
            run_demo(
                args.url,
                args.video,
                questions=questions,
                fps=args.fps,
                send_max_edge=args.send_max_edge,
                duration=args.duration,
                realtime=args.realtime,
                max_tokens=args.max_tokens,
                session=session,
                quiet=args.quiet,
            )
        )
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # connection refused, server error messages, undecodable video, ...
        print(f"lore-omni demo: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.json_path:
        write_json(args.json_path, summary)
    return 0


def print_info() -> int:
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return run_server(args)
    if args.command == "demo":
        return run_demo(args)
    if args.command == "info":
        return print_info()
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
