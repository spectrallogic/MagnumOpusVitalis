"""Extract an emotion basis from a host and cache it.

One forward per prompt, batched. The result is a few hundred kilobytes.
Later runs of the same model, layer, and prompt set load the file instead
of touching the host.

    direction_i = normalize(mean(h | emotion_i) − mean(h | the other emotions))
    valence     = normalize(mean(h | pleasant) − mean(h | unpleasant))
    scale_i     = ||mean(h | emotion_i) − mean(h | the other emotions)||

One-versus-rest, not emotion-minus-neutral. On Qwen2.5-1.5B the neutral
contrast pointed every emotion the same way (minimum cosine about +0.22 at
every layer that was probed): the dominant difference was "affective wording
versus a flat sentence," which all nine classes share. Subtracting the other
emotions removes that shared axis, and opposed pairs appear. The neutral mean
is still stored as the centering baseline, so an ordinary sentence does not
look emotional just because it is a sentence.

``scale_i`` puts a class mean near 1 on its own direction. ``residual_rms``
is the per-coordinate RMS of the states that were read, so a steering
coefficient can be judged against the size of the residual stream.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from vitalis.basis import BASIS_VERSION, EmotionBasis
from vitalis.mathutil import unit
from vitalis.prompts import NEUTRAL, PLEASANT, UNPLEASANT, catalog, prompt_hash


def cache_path(model_id: str, layer: int, prompts: str | None = None) -> Path:
    digest_src = f"v{BASIS_VERSION}|{model_id}|layer={int(layer)}|{prompts or prompt_hash()}"
    import hashlib

    digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:20]
    root = Path(os.environ.get("VITALIS_CACHE", str(Path.home() / ".cache" / "vitalis")))
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)[:48]
    return root / f"{safe}-L{int(layer)}-{digest}.npz"


def extract_basis(host, layer: int | None = None, *, progress: bool = True) -> EmotionBasis:
    """``host.encode_many(texts) -> array (n, hidden)`` with steering off."""
    if layer is None:
        layer = int(getattr(host, "layer"))
    names = tuple(catalog().keys())
    if progress:
        print(f"extracting {len(names)} emotion directions at layer {layer} from {host.model_id}")
    neutral = _mean_hidden(host, NEUTRAL, "neutral", progress)
    means = {}
    collected = [neutral]
    for name in names:
        means[name] = _mean_hidden(host, catalog()[name], name, progress)
        collected.append(means[name])
    directions = []
    scales = []
    separations = {}
    for name in names:
        others = np.mean([means[other] for other in names if other != name], axis=0)
        raw = means[name] - others
        scale = float(np.linalg.norm(raw))
        if scale < 1e-6:
            raise RuntimeError(
                f"emotion {name!r} produced a ~zero direction at layer {layer}. "
                "Try another layer, or check that the host is actually running."
            )
        directions.append(unit(raw))
        scales.append(scale)
        # How far the class mean sits from neutral, in units of the spread
        # of the class around its own mean. Recorded, not used as a gate.
        separations[name] = round(scale, 5)
    pleasant = _mean_hidden(host, PLEASANT, "pleasant", progress)
    unpleasant = _mean_hidden(host, UNPLEASANT, "unpleasant", progress)
    valence_raw = pleasant - unpleasant
    valence = unit(valence_raw)
    if float(np.linalg.norm(valence)) < 1e-8:
        valence = None
    # RMS from the class means is only a stand-in; prefer a host-provided
    # measurement when the host recorded token states. Means still give a
    # usable scale: the per-coordinate RMS of the states we averaged.
    stack = np.stack(collected + [pleasant, unpleasant], axis=0)
    residual_rms = float(np.sqrt(np.mean(stack**2)))
    meta = {
        "separations": separations,
        "prompt_hash": prompt_hash(),
        "contrast": "one-vs-rest",
        "extracted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "valence_norm": None if valence is None else round(float(np.linalg.norm(valence_raw)), 5),
    }
    basis = EmotionBasis(
        names=names,
        directions=np.stack(directions, axis=0),
        projection_scale=np.asarray(scales, dtype=np.float64),
        baseline=neutral,
        residual_rms=residual_rms,
        layer=int(layer),
        model_id=str(host.model_id),
        valence_direction=valence,
        metadata=meta,
    )
    if progress:
        _print_geometry(basis)
    return basis


RECOMMENDED_HOST = "Qwen/Qwen2.5-1.5B-Instruct"
# Middle block on the 28-layer 1.5B model. Chosen after a layer sweep:
# one-versus-rest opposes some pairs here, and "the bench we sat on" sits
# nearer the death sentence than a paperclip sentence does. The generic
# 62% default is still used for every other host.
RECOMMENDED_LAYER = 16


def bundled_basis(model_id: str, layer: int) -> tuple[EmotionBasis, Path] | None:
    """A basis shipped in ``bases/`` for this model, layer, and prompt catalog."""
    root = Path(__file__).resolve().parents[1] / "bases"
    if not root.is_dir():
        return None
    from vitalis.prompts import prompt_hash

    want = prompt_hash()
    for path in sorted(root.glob("*.npz")):
        try:
            basis = EmotionBasis.load(path)
        except (OSError, ValueError, KeyError):
            continue
        if basis.model_id != model_id or basis.layer != int(layer):
            continue
        if basis.metadata.get("prompt_hash") not in (None, want):
            continue
        if basis.metadata.get("prompt_hash") == want:
            return basis, path
    return None


def load_or_extract(
    host,
    layer: int | None = None,
    *,
    force: bool = False,
    progress: bool = True,
) -> tuple[EmotionBasis, Path]:
    if layer is None:
        layer = int(getattr(host, "layer"))
    if not force:
        bundled = bundled_basis(str(host.model_id), int(layer))
        if bundled is not None:
            basis, path = bundled
            if progress:
                print(f"using shipped basis {path}")
            return basis, path
    path = cache_path(host.model_id, layer)
    if path.exists() and not force:
        if progress:
            print(f"loading cached basis {path}")
        return EmotionBasis.load(path), path
    basis = extract_basis(host, layer, progress=progress)
    basis.save(path)
    if progress:
        print(f"cached basis at {path} ({path.stat().st_size} bytes)")
    return basis, path


def coefficient_for_fraction(basis: EmotionBasis, fraction: float) -> float:
    """L2 coefficient whose per-coordinate RMS is ``fraction`` of the residual.

    A unit vector contributes ``1/sqrt(d)`` per coordinate. Multiplying by
    ``residual_rms * sqrt(d)`` makes ``fraction`` portable across models whose
    activations differ in scale. The planted demo basis has residual RMS
    ``1/sqrt(d)``, so the coefficient equals the fraction there.
    """
    return float(fraction) * float(basis.residual_rms) * float(np.sqrt(basis.hidden_size))


def apply_steer_coefficients(config, basis: EmotionBasis, emotion_alpha: float | None, fraction: float = 0.18) -> None:
    """Set emotion, subconscious, and memory alphas, keeping the 3 : 1 : 1.5 ratio.

    When ``emotion_alpha`` is omitted, the emotion coefficient is the one
    whose full-intensity per-coordinate RMS is ``fraction`` of the host
    residual. A fixed L2 coefficient of 3 is invisible on models whose
    activations are large, and overwhelming on the planted demo basis, so
    real hosts go through this and the mechanism demo does not.
    """
    if emotion_alpha is None:
        emotion_alpha = coefficient_for_fraction(basis, fraction)
    emotion_alpha = float(emotion_alpha)
    config.emotion_alpha = emotion_alpha
    config.subconscious_alpha = emotion_alpha / 3.0
    config.memory_alpha = emotion_alpha * 0.5


def steer_fraction(basis: EmotionBasis, alpha: float) -> float:
    """Per-coordinate size of a full-intensity steer, relative to residual RMS.

    A unit vector has per-coordinate RMS ``1/sqrt(d)``. Dividing by the
    measured residual RMS gives the fraction of a typical activation that
    ``alpha`` adds when emotion intensity saturates. Above 1 the steer is
    larger than the residual it is added to, which usually garbles text.
    """
    denom = basis.residual_rms * np.sqrt(basis.hidden_size)
    if denom < 1e-8:
        return float("inf")
    return float(alpha / denom)


def _mean_hidden(host, prompts: tuple[str, ...] | list[str], label: str, progress: bool) -> np.ndarray:
    if progress:
        print(f"  {label:<12} {len(prompts)} prompts", flush=True)
    hidden = host.encode_many(list(prompts))
    if hidden.ndim != 2 or hidden.shape[0] != len(prompts):
        raise RuntimeError(f"encode_many returned shape {hidden.shape} for {label}")
    return hidden.mean(axis=0)


def _print_geometry(basis: EmotionBasis) -> None:
    print("\ncosine between extracted directions (the host's geometry, not imposed):")
    header = " ".join(f"{name[:8]:>8}" for name in basis.names)
    print(f"{'':12} {header}")
    for i, name in enumerate(basis.names):
        row = " ".join(f"{basis.gram[i, j]:8.2f}" for j in range(basis.k))
        print(f"{name:<12} {row}")
    suggested = coefficient_for_fraction(basis, 0.18)
    print(
        f"\nresidual RMS {basis.residual_rms:.4f}  "
        f"coefficient {suggested:.1f} is 0.18× a typical coordinate at full intensity"
    )
