"""Analytics tab: how the memory system behaves, turn by turn.

Colours are the validated categorical palette (slots in fixed order), with separate light and
dark steps. Every chart has hover tooltips, and a table view sits below for exact values.
"""

from __future__ import annotations

from html import escape
from statistics import median

import altair as alt
import pandas as pd
import streamlit as st

PALETTE = {
    "light": {"series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"], "ink": "#0b0b0b",
              "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#ffffff"},
    "dark": {"series": ["#3987e5", "#d95926", "#199e70", "#c98500"], "ink": "#f0efec",
             "muted": "#898781", "grid": "#2c2c2a", "axis": "#383835", "surface": "#1a1a19"},
}
EVENTS = ["ADD", "UPDATE", "DELETE"]
STAGES = ["Recall", "Reply", "Extract", "Decide"]


def _mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def _style(chart: alt.Chart, p: dict, height: int = 220) -> alt.Chart:
    return (
        chart.properties(height=height)
        .configure(background="transparent", font="Inter, system-ui, sans-serif")
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=p["muted"], titleColor=p["muted"], gridColor=p["grid"],
                        domainColor=p["axis"], tickColor=p["axis"], labelFontSize=11,
                        titleFontSize=11, titleFontWeight="normal", gridWidth=0.5)
        .configure_axisX(grid=False, labelAngle=0)
        .configure_legend(labelColor=p["ink"], titleColor=p["muted"], orient="top",
                          labelFontSize=11, titleFontSize=11, symbolType="square", padding=0)
    )


def _kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(
        f'<div class="kpi"><div class="kpi-label">{escape(label)}</div>'
        f'<div class="kpi-value">{escape(value)}</div><div class="kpi-sub">{escape(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def _title(text: str, sub: str) -> None:
    st.markdown(f'<div class="chart-title">{escape(text)}</div><div class="chart-sub">{escape(sub)}</div>',
                unsafe_allow_html=True)


def render(rows: list[dict], memory_count: int, min_score: float | None) -> None:
    if not rows:
        st.markdown('<div class="empty">No conversation yet. Chat for a few turns and the '
                    "analytics will appear here.</div>", unsafe_allow_html=True)
        return

    p = PALETTE[_mode()]
    df = pd.DataFrame(rows)
    df["turn"] = range(1, len(df) + 1)
    # Every chart shares the same x domain, so turns without changes still appear as gaps.
    turn_x = alt.X("turn:O", title="Turn", scale=alt.Scale(domain=list(range(1, len(df) + 1))))
    for col in ("recall_ms", "reply_ms", "extract_ms", "decide_ms"):
        df[col] = df[col].fillna(0.0)
    df["total_s"] = (df.recall_ms + df.reply_ms + df.extract_ms + df.decide_ms) / 1000

    changes = int(df.adds.sum() + df.updates.sum() + df.deletes.sum())
    corrections = int(df.updates.sum() + df.deletes.sum())
    c1, c2, c3, c4 = st.columns(4)
    _kpi(c1, "Turns", f"{len(df)}", "messages this session")
    _kpi(c2, "Memories", f"{memory_count}", f"{changes} changes, {corrections} corrections")
    _kpi(c3, "Response time", f"{median(df.total_s):.1f} s", "median, reply + learning")
    _kpi(c4, "Tokens per turn", f"{int(df.tokens.mean()):,}", "all model calls")

    # 1. Memory changes per turn (stacked; three event types, slots 1-3)
    _title("Memory changes per turn", "What the assistant learned, corrected or forgot after each message")
    ev = df.melt(id_vars="turn", value_vars=["adds", "updates", "deletes"], var_name="event", value_name="count")
    ev["event"] = ev.event.map({"adds": "ADD", "updates": "UPDATE", "deletes": "DELETE"})
    ev = ev[ev["count"] > 0]
    if ev.empty:
        st.caption("No memory changes yet.")
    else:
        chart = alt.Chart(ev).mark_bar(stroke=p["surface"], strokeWidth=2, size=18).encode(
            x=turn_x,
            y=alt.Y("count:Q", title="Changes", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("event:N", title=None, sort=EVENTS,
                            scale=alt.Scale(domain=EVENTS, range=p["series"][:3])),
            order=alt.Order("event_order:Q"),
            tooltip=[alt.Tooltip("turn:O", title="Turn"), alt.Tooltip("event:N", title="Event"),
                     alt.Tooltip("count:Q", title="Count")],
        ).transform_calculate(event_order=f"indexof({EVENTS}, datum.event)")
        st.altair_chart(_style(chart, p), use_container_width=True)

    # 2. Where the time goes (stacked; four stages, slots 1-4)
    _title("Where the time goes", "Seconds per turn, split by pipeline stage")
    tm = df.melt(id_vars="turn", value_vars=["recall_ms", "reply_ms", "extract_ms", "decide_ms"],
                 var_name="stage", value_name="ms")
    tm["stage"] = tm.stage.map(dict(zip(["recall_ms", "reply_ms", "extract_ms", "decide_ms"], STAGES)))
    tm["seconds"] = tm.ms / 1000
    chart = alt.Chart(tm).mark_bar(stroke=p["surface"], strokeWidth=2, size=18).encode(
        x=turn_x,
        y=alt.Y("seconds:Q", title="Seconds"),
        color=alt.Color("stage:N", title=None, sort=STAGES, scale=alt.Scale(domain=STAGES, range=p["series"])),
        order=alt.Order("stage_order:Q"),
        tooltip=[alt.Tooltip("turn:O", title="Turn"), alt.Tooltip("stage:N", title="Stage"),
                 alt.Tooltip("seconds:Q", title="Seconds", format=".2f")],
    ).transform_calculate(stage_order=f"indexof({STAGES}, datum.stage)")
    st.altair_chart(_style(chart, p), use_container_width=True)

    # 3. Recall relevance (one series: no legend; the cut-off is a labelled rule)
    _title("Recall relevance", "Best memory match per turn; matches under the cut-off are not shown to the model")
    rel = df[["turn", "top_score", "recalled"]].dropna(subset=["top_score"])
    if rel.empty:
        st.caption("No memories were relevant enough to recall yet.")
    else:
        dots = alt.Chart(rel).mark_point(filled=True, size=90, color=p["series"][0],
                                         stroke=p["surface"], strokeWidth=2).encode(
            x=turn_x,
            y=alt.Y("top_score:Q", title="Similarity", scale=alt.Scale(domain=[0.3, 1])),
            tooltip=[alt.Tooltip("turn:O", title="Turn"),
                     alt.Tooltip("top_score:Q", title="Best match", format=".3f"),
                     alt.Tooltip("recalled:Q", title="Memories recalled")],
        )
        layers = [dots]
        if min_score is not None:
            cut = pd.DataFrame({"y": [min_score], "label": [f"cut-off {min_score:.2f}"]})
            layers.append(alt.Chart(cut).mark_rule(color=p["muted"], strokeDash=[4, 4]).encode(y="y:Q"))
            layers.append(alt.Chart(cut).mark_text(align="left", dx=4, dy=-6, color=p["muted"], fontSize=11)
                          .encode(y="y:Q", x=alt.value(0), text="label:N"))
        st.altair_chart(_style(alt.layer(*layers), p, 180), use_container_width=True)

    with st.expander("Table view"):
        table = df[["turn", "recall_ms", "reply_ms", "extract_ms", "decide_ms", "tokens", "recalled",
                    "top_score", "facts", "adds", "updates", "deletes"]].round(
            {"recall_ms": 0, "reply_ms": 0, "extract_ms": 0, "decide_ms": 0, "top_score": 3})
        st.dataframe(table, hide_index=True, use_container_width=True)
