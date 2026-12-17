"""Command line: ``python -m vitalis demo|chat|extract|gate``."""

from __future__ import annotations

import argparse

from vitalis import __version__
from vitalis.config import VitalisConfig
from vitalis.demo import run_mechanism_demo, run_model_demo
from vitalis.extract import RECOMMENDED_HOST, RECOMMENDED_LAYER
from vitalis.format import format_state, format_turn


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="vitalis",
        description="One latent-space add-on: emotion as pressure, memory, relationships, and a layered subconscious.",
    )
    parser.add_argument("--version", action="version", version=f"vitalis {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="scripted conversation (no model unless --model is set)")
    _add_model_args(demo)
    demo.add_argument("--max-new-tokens", type=int, default=48)

    chat = commands.add_parser("chat", help="talk to a host model through the overlay")
    _add_model_args(chat, model_required=True)
    chat.add_argument("--max-new-tokens", type=int, default=80)

    extract = commands.add_parser("extract", help="extract or reload a cached emotion basis")
    _add_model_args(extract, model_required=True)

    commands.add_parser(
        "gate",
        help="show the zero-init write gate on a tiny random GPT-2 (no download)",
    )

    args = parser.parse_args(argv)
    if args.command == "gate":
        from vitalis.gate import run_gate_demo

        print(run_gate_demo(), end="")
        return
    if getattr(args, "model", None) == RECOMMENDED_HOST and getattr(args, "layer", None) is None:
        args.layer = RECOMMENDED_LAYER
    if args.command == "demo" and not args.model:
        print(run_mechanism_demo(), end="")
        return
    if args.command == "demo":
        print(
            run_model_demo(
                args.model,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                rebuild_basis=args.rebuild_basis,
                layer=args.layer,
                emotion_alpha=args.emotion_alpha,
                trust_remote_code=args.trust_remote_code,
                gate=args.gate,
            ),
            end="",
        )
        return
    if args.command == "extract":
        _extract(args)
        return
    _chat(args)


def _add_model_args(parser: argparse.ArgumentParser, model_required: bool = False) -> None:
    parser.add_argument("--model", default=None, required=model_required, help="Hugging Face id or local path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layer", type=int, default=None, help="block index; default is ~62%% through the stack")
    parser.add_argument("--rebuild-basis", action="store_true")
    parser.add_argument("--emotion-alpha", type=float, default=None, help="relative weight of emotion inside the life vector")
    parser.add_argument(
        "--gate",
        type=float,
        default=None,
        help="RMSNorm write-gate value. Omit to open a shut gate to the 0.18 residual fraction. 0 leaves it shut.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")


def _extract(args) -> None:
    from vitalis.extract import (
        apply_steer_coefficients,
        coefficient_for_fraction,
        load_or_extract,
        steer_fraction,
    )
    from vitalis.hosts.transformers_host import load_transformers_host

    host = load_transformers_host(
        args.model,
        device=args.device,
        layer=args.layer,
        trust_remote_code=args.trust_remote_code,
    )
    try:
        basis, path = load_or_extract(host, host.layer, force=args.rebuild_basis, progress=True)
        alpha = (
            coefficient_for_fraction(basis, 0.18)
            if args.emotion_alpha is None
            else args.emotion_alpha
        )
        print(f"\n{basis.k} directions, hidden {basis.hidden_size}, layer {basis.layer}")
        print(f"cache {path}")
        print(f"alpha {alpha:.2f} → {steer_fraction(basis, alpha):.2f}× residual RMS at full intensity")
    finally:
        host.close()


def _chat(args) -> None:
    from vitalis.engine import Vitalis
    from vitalis.extract import apply_steer_coefficients, load_or_extract
    from vitalis.hosts.transformers_host import load_transformers_host

    host = load_transformers_host(
        args.model,
        device=args.device,
        layer=args.layer,
        trust_remote_code=args.trust_remote_code,
    )
    try:
        basis, path = load_or_extract(host, host.layer, force=args.rebuild_basis, progress=True)
        config = VitalisConfig(
            seed=0,
            auto_wall_clock=True,
            max_new_tokens=args.max_new_tokens,
        )
        apply_steer_coefficients(config, basis, args.emotion_alpha)
        engine = Vitalis(host, basis, config)
        from vitalis.gate import attach_opened_gate

        gate_line = attach_opened_gate(host, args.gate)
        print(
            f"\nVitalis on {args.model}, layer {basis.layer}. Basis cache {path.name}.\n"
            f"{gate_line}\n"
            "Commands: /state   /dwell 30   /save path.npz   /quit\n"
            "Emotion is not written into the prompt. Waiting decays it.\n"
        )
        while True:
            try:
                text = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            if text in {"/quit", "/exit"}:
                break
            if text == "/state":
                print(format_state(engine))
                continue
            if text.startswith("/dwell") or text.startswith("/elapse"):
                parts = text.split()
                seconds = float(parts[1]) if len(parts) > 1 else 10.0
                engine.dwell(seconds)
                print(format_state(engine))
                continue
            if text.startswith("/save"):
                parts = text.split(maxsplit=1)
                if len(parts) != 2:
                    print("usage: /save path.npz")
                    continue
                engine.save_state(parts[1])
                print(f"saved {parts[1]}")
                continue
            result = engine.respond(text)
            print(format_turn(engine, result))
            print()
    finally:
        host.close()
