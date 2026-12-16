"""The no-download conversation has to show the mechanisms, not just print."""

from vitalis.demo import lab_report, mechanism_session


def test_lab_report_shows_onset_decay_and_conflict():
    text = lab_report()
    assert "fear" in text and "sadness" in text
    assert "conflict" in text
    assert "half-life" in text


def test_mechanism_conversation_shows_a_life():
    session = mechanism_session()
    assert session.fear_before_dwell > 0.45
    assert session.sadness_before_dwell > 0.3
    # After a short dwell the fast channel has fallen further than the slow one.
    assert session.sadness_after_dwell > session.fear_after_dwell
    assert session.fear_after_dwell < session.fear_before_dwell
    assert session.death_held
    assert session.paper_forgotten
    # The bench sentence is not a sadness prompt. The feeling comes back with the memory.
    assert abs(session.bench_appraisal_sadness) < 0.2
    assert session.bench_recalled_death
    assert session.sadness_after_bench > session.sadness_before_bench + 0.08
    assert session.death_reply != session.death_unsteered
    assert "friend" in session.death_unsteered.lower()
    assert any(word in session.death_reply.lower() for word in ("sorry", "shock", "afraid"))
    assert session.surprise_count >= 1
    assert "Emotion words never enter the prompt" in session.transcript
