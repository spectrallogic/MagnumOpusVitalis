"""Text panels for the demo and the chat loop."""

from __future__ import annotations

import numpy as np

from vitalis.engine import Turn, Vitalis


def channel_block(names: tuple[str, ...] | list[str], coords: np.ndarray, width: int = 18) -> str:
    lines = []
    for name, value in zip(names, coords):
        magnitude = min(1.0, abs(float(value)))
        filled = int(round(magnitude * width))
        bar = "█" * filled + "·" * (width - filled)
        lines.append(f"  {name:<12} {bar} {float(value):+6.2f}")
    return "\n".join(lines)


def format_turn(engine: Vitalis, turn: Turn) -> str:
    names = engine.basis.names
    recalled = ", ".join(
        f"#{item.trace.id} ({item.strength:.2f}{' faded' if item.faded else ''}, {item.trace.source}) { _short(item.trace.text) }"
        for item in turn.recalls
    ) or "(none)"
    thought = turn.thought
    flag = " surprise" if thought.surprise else ""
    lines = [
        f"t={turn.time_s:7.1f}s",
        f"you › {turn.user}",
        "appraisal  " + _top(names, turn.appraisal),
        "emotion",
        channel_block(names, turn.emotion),
        "mood",
        channel_block(names, turn.mood),
        (
            f"conflict {turn.conflict:.3f}   intensity {turn.intensity:.2f}   "
            f"valence {turn.valence:+.2f}   unnamed pressure {turn.unnamed_pressure:.2f}"
        ),
        f"recalled   {recalled}",
        f"thought    [{thought.source}{flag} {thought.salience:.2f}] {thought.gloss}",
        f"steer ‖δ‖  {turn.steering_norm:.2f}",
    ]
    bubble = getattr(turn, "bubble", None)
    if bubble is not None and bubble.rows:
        lines.append("layers     " + " · ".join(bubble.notes))
        shown = [row for row in bubble.rows if row.status == "surfaced"]
        shown += [row for row in bubble.rows if row.status.startswith("pruned")][:4]
        for row in shown:
            lines.append(
                f"  {row.status:<16} {row.source:<16} "
                f"b {row.benefit:+.2f}  r {row.risk:.2f}  a {row.accuracy:.2f}  e {row.affect:+.2f}  "
                f"{_short(row.gloss, 48)}"
            )
    if turn.unsteered is not None:
        lines.append(f"unsteered  {turn.unsteered}")
    lines.append(f"vitalis ›  {turn.reply}")
    return "\n".join(lines)


def format_state(engine: Vitalis) -> str:
    snap = engine.snapshot()
    lines = [
        f"t={snap['t']:.1f}s  conflict={snap['conflict']:.3f}  "
        f"valence={snap['valence']:+.2f}  |P|={snap['pressure_norm']:.2f}",
        "emotion",
        channel_block(engine.basis.names, engine.field.a),
        "mood",
        channel_block(engine.basis.names, engine.field.m),
        "memories",
    ]
    if not snap["memories"]:
        lines.append("  (none)")
    for item in snap["memories"]:
        mark = "faded" if item["faded"] else "held"
        lines.append(
            f"  #{item['id']} {mark:<5} {item['source']:<8} "
            f"str={item['strength']:.3f} sig={item['significance']:.2f} "
            f"reh={item['rehearsals']}  {_short(item['text'], 64)}"
        )
    rels = snap.get("relations") or []
    people = [item for item in rels if item["kind"] != "event"]
    if people:
        lines.append("relations")
        for item in people[:8]:
            lines.append(
                f"  {item['kind']:<7} {item['label']:<16} str={item['strength']:.2f}"
            )
    if snap["forgotten"]:
        lines.append("forgotten")
        for text in snap["forgotten"][-6:]:
            lines.append(f"  · {_short(text, 64)}")
    return "\n".join(lines)


def format_thoughts(thoughts) -> str:
    if not thoughts:
        return "(no background thoughts)"
    lines = []
    for thought in thoughts:
        if thought.source == "none":
            continue
        flag = " !" if thought.surprise else "  "
        lines.append(f"{flag} [{thought.source}] {thought.gloss}")
    return "\n".join(lines[-8:]) or "(only quiet)"


def _top(names, coords, n: int = 3) -> str:
    order = sorted(zip(names, coords), key=lambda item: -abs(float(item[1])))
    parts = [f"{name} {float(value):+.2f}" for name, value in order[:n] if abs(float(value)) > 0.05]
    return ", ".join(parts) if parts else "(flat)"


def _short(text: str, limit: int = 56) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1] + "…"
