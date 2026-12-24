"""The tables of the evaluation page."""

from collections.abc import Sequence

from src.evaluation.judge import METRICS
from src.evaluation.metrics import average
from src.evaluation.runner import Row

MARK = {True: "✓", False: "✕", None: "–"}


def scores(rows: Sequence[Row]) -> dict[str, tuple[int, int]]:
    """For each metric: how many answers passed, out of how many were marked."""
    marks = {metric.id: [row.passed(metric.id) for row in rows] for metric in METRICS}
    return {name: (values.count(True), len(values) - values.count(None)) for name, values in marks.items()}


def cost(rows: Sequence[Row]) -> str:
    done = [row for row in rows if row.status == "completed"]
    if not done:
        return "No answer was finished."
    return (
        f"On average {average([row.seconds for row in done]):.1f} s, "
        f"{average([row.model_calls for row in done]):.0f} model calls and "
        f"{average([row.input_tokens for row in done]):,.0f} tokens in for each answer, without the marking."
    )


def answers(rows: Sequence[Row]) -> list[dict]:
    """One line per answer, like an experiment in LangSmith."""
    return [
        {
            "Approach": row.arm,
            "Question": row.question,
            **{metric.name: MARK[row.passed(metric.id)] for metric in METRICS},
            "Time (s)": row.seconds,
        }
        for row in rows
    ]
