"""Shared display pieces for the app pages.

Every page that shows a feedback record uses these, so a flag or a fluency
metric looks the same everywhere in the app.
"""
from __future__ import annotations

import streamlit as st

from src.app.notice import FEEDBACK_DISCLAIMER

# Display order and headings of flag types.
TYPE_TITLES = {"grammar": "Grammar", "filler": "Fillers", "fluency": "Fluency"}


# Below this much speech (first word start to last word end) the speaking
# rate is not shown: on a 2-second answer one extra word changes it by ~30 wpm.
MIN_SPEECH_S = 5.0


def speech_seconds(words: list[dict]) -> float | None:
    """Time from the first timed word's start to the last one's end, or None."""
    timed = [w for w in words if w["start"] is not None and w["end"] is not None]
    if not timed:
        return None
    return timed[-1]["end"] - timed[0]["start"]


def render_fluency(fluency: dict | None, words: list[dict] | None = None) -> None:
    """Show speaking rate, long pauses, average pause and fillers as four metrics.

    Human transcripts have no word timings (fluency is None): show a short note instead.
    If words are given and there is less than MIN_SPEECH_S of speech, the
    speaking rate is replaced by a note that the answer is too short to measure.
    """
    if fluency is None:
        st.caption("Fluency needs word timings, which this transcript does not have.")
        return
    seconds = speech_seconds(words or [])
    too_short = seconds is not None and seconds < MIN_SPEECH_S

    rate, pauses, avg_pause, fillers = st.columns(4)
    rate.metric("Speaking rate", "too short" if too_short else f"{fluency['wpm']:.0f} wpm")
    pauses.metric("Long pauses", fluency["n_pauses"])
    avg_pause.metric("Average pause", f"{fluency['mean_pause_s']:.2f} s" if fluency["n_pauses"] else "none")
    fillers.metric("Fillers", fluency["filler_count"])
    if too_short:
        st.caption(f"Speaking rate needs at least {MIN_SPEECH_S:.0f} seconds of speech to be meaningful.")


def render_flag(flag: dict) -> None:
    """One flag in a bordered box: words, message, suggestion and ASR confidence."""
    with st.container(border=True):
        st.markdown(f"**{flag['text']}** · {flag['message']}")
        if flag["suggestion"]:
            st.markdown(f"Try: *{flag['suggestion']}*")
        if flag["asr_confidence"] is not None:
            st.caption(f"Recognition confidence: {flag['asr_confidence']:.0%}")


def render_feedback(record: dict) -> None:
    """Show the flags a learner would see (shown = True), grouped by type.

    Always starts with the disclaimer that the feedback is automatic and may
    contain speech-recognition errors (data notice, MO2).

    Flags hidden by the gate (shown = False) are only counted, so the page
    also works after gating. No shown flags: a short positive note.
    """
    st.caption(f":material/info: {FEEDBACK_DISCLAIMER}")
    flags = record["feedback"]
    shown = [f for f in flags if f["shown"]]
    hidden = len(flags) - len(shown)

    if not shown:
        st.success("No feedback for this answer.")
    for ftype, title in TYPE_TITLES.items():
        group = [f for f in shown if f["type"] == ftype]
        if not group:
            continue
        st.markdown(f"#### {title}")
        for flag in group:
            render_flag(flag)

    if hidden:
        st.caption(f"{hidden} more flag(s) hidden because they are likely speech-recognition errors.")
