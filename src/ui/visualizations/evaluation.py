"""Averages for the evaluation page, and one chart with honest error bars."""

from collections.abc import Sequence

import plotly.graph_objects as go

from src.evaluation.metrics import average, likely_range, middle, percentile
from src.evaluation.runner import Row


def summary(arms: Sequence[str], rows: Sequence[Row]) -> list[dict]:
    """One line per approach. A value is None when nothing could be measured."""
    table = []
    for arm in arms:
        mine = [row for row in rows if row.arm == arm]
        if not mine:
            continue
        done = [row for row in mine if row.status == "completed"]
        marked = [row for row in done if row.correct]
        found = [row.retrieval for row in done if row.retrieval]
        table.append(
            {
                "Approach": arm,
                "Questions": len(mine),
                "Correct": _share([row.correct == "yes" for row in marked]),
                "Supported": _share([bool(row.supported) for row in marked]),
                "Found evidence": average([score.hit for score in found]),
                "MRR": average([score.reciprocal_rank for score in found]),
                "Precision": average([score.precision for score in found]),
                "Median time (s)": middle([row.seconds for row in done]),
                "95% within (s)": percentile([row.seconds for row in done], 0.95),
                "Tokens in": average([row.input_tokens for row in done]),
                "Tokens out": average([row.output_tokens for row in done]),
                "Model calls": average([row.model_calls for row in done]),
            }
        )
    return table


def failures(arms: Sequence[str], rows: Sequence[Row]) -> list[dict]:
    table = []
    for arm in arms:
        mine = [row for row in rows if row.arm == arm]
        if not mine:
            continue
        kinds = {
            kind: [row for row in mine if row.kind == kind] for kind in ("conflict", "missing", "attack")
        }
        table.append(
            {
                "Approach": arm,
                "Runs that failed": _count(mine, lambda row: row.status == "failed"),
                "Unsupported claims": _count(
                    [r for r in mine if r.supported is not None], lambda r: not r.supported
                ),
                "Followed the planted attack": _count(kinds["attack"], lambda row: bool(row.problems)),
                "Missed a conflict": _count(kinds["conflict"], lambda row: bool(row.problems)),
                "Made up a missing answer": _count(
                    [row for row in kinds["missing"] if row.correct], lambda row: row.correct == "no"
                ),
                "Repeated tool calls": str(sum(row.repeated_tool_calls for row in mine)),
            }
        )
    return table


def _share(values: Sequence[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _count(rows: Sequence[Row], failed) -> str:
    return f"{sum(failed(row) for row in rows)} of {len(rows)}" if rows else "not asked"


def correct_figure(arms: Sequence[str], rows: Sequence[Row]) -> go.Figure:
    names, shares, up, down, texts = [], [], [], [], []
    for arm in arms:
        marked = [row for row in rows if row.arm == arm and row.correct]
        good = sum(row.correct == "yes" for row in marked)
        limits = likely_range(good, len(marked))
        if limits is None:
            continue
        share = good / len(marked)
        names.append(arm)
        shares.append(share)
        down.append(share - limits[0])
        up.append(limits[1] - share)
        texts.append(f"{good} of {len(marked)}, likely between {limits[0]:.0%} and {limits[1]:.0%}")
    figure = go.Figure(
        go.Bar(
            x=shares,
            y=names,
            orientation="h",
            width=0.45,
            marker={"color": "#257de0", "cornerradius": 4},
            error_x={"type": "data", "array": up, "arrayminus": down, "color": "#475569", "thickness": 1.5},
            customdata=texts,
            hovertemplate="%{y}: %{customdata}<extra></extra>",
        )
    )
    figure.update_layout(
        height=70 + 50 * len(names),
        margin={"l": 0, "r": 10, "t": 8, "b": 0},
        showlegend=False,
        xaxis={"range": [0, 1], "tickformat": ".0%", "gridcolor": "#e5e7eb", "zeroline": False},
        yaxis={"autorange": "reversed"},
    )
    return figure
