"""One configuration object for the overlay.

Times are in seconds of *engine time*. Engine time advances when ``elapse``
or ``dwell`` is called, and, if ``auto_wall_clock`` is set, by the wall time
between turns. It is not a claim about subjective time.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VitalisConfig:
    # Pressure field.
    pressure_half_life_s: float = 6.0
    beta: float = 1.25
    inhibition: float = 0.55
    mood_tau_s: float = 75.0
    mood_weight: float = 0.35
    substep_s: float = 0.05

    # From a hidden state to a force, and from feeling to a residual addend.
    # Alphas are classical activation-addition coefficients on unit vectors.
    appraisal_gain: float = 1.35
    emotion_alpha: float = 3.0
    subconscious_alpha: float = 1.0
    memory_alpha: float = 1.5
    settle_s: float = 2.6
    reevoke_settle_s: float = 2.2

    # Memory. Significance is a weighted sum of vector quantities; stability
    # then follows an exponential Ebbinghaus curve capped at tau_max_s.
    arousal_weight: float = 1.7
    novelty_weight: float = 0.28
    valence_weight: float = 0.22
    relevance_weight: float = 0.30
    rehearsal_weight: float = 0.18
    tau_min_s: float = 80.0
    tau_growth: float = 1.15
    tau_max_s: float = 6.0 * 3600.0
    strength_base: float = 1.0
    strength_gain: float = 0.85
    fade_threshold: float = 0.22
    forget_threshold: float = 0.07
    rehearsal_boost: float = 0.40
    capacity: int = 300
    consolidate_cosine: float = 0.985
    max_imagined_fraction: float = 0.25
    imagined_confidence: float = 0.45
    imagined_sig_scale: float = 0.55
    mood_congruent: float = 0.65
    min_recall_cosine: float = 0.30
    recall_k: int = 3
    reevoke_gain: float = 1.05

    # Subconscious sea. surprise_rate is charge per second; the channel opens
    # when charge reaches 1, then has to rebuild. That is the old stack's
    # surprise accumulator, without a background thread.
    sea_noise: int = 5
    sea_memory: int = 4
    sea_sparks: int = 3
    spark_pool: int = 16
    l1_keep: int = 8
    l2_keep: int = 3
    surprise_rate: float = 0.20
    surprise_jitter: float = 0.25
    conflict_surprise_gain: float = 0.80
    emotion_sample_bias: float = 1.40
    noise_emotion_bias: float = 0.35
    sample_temperature: float = 4.0
    blend_margin: float = 0.20
    thought_force: float = 0.10
    # Futures and the filters above them. Accuracy is a grounding weight.
    # Benefit and risk are heuristics (see subconscious.py). Affect is the
    # cosine with the emotion latent. noise_from_arousal is extra noise
    # vectors per unit of ||a||. future_noise is the mix amplitude per unit.
    noise_from_arousal: float = 3.0
    future_noise: float = 0.55
    accuracy_floor: float = 0.34
    risk_ceiling: float = 0.72
    relation_similar: float = 0.55

    # Conversation loop.
    auto_wall_clock: bool = False
    max_history_turns: int = 6
    dwell_interval_s: float = 2.0
    imagine_blends: bool = True
    seed: int = 0
    layer_fraction: float = 0.62
    spark_count: int = 512
    max_new_tokens: int = 80
