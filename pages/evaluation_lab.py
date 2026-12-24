import csv
import io

import streamlit as st

from src.config.models import DEMO_MODEL, ModelConfigError, missing_key
from src.evaluation.dataset import documents
from src.evaluation.judge import METRICS
from src.evaluation.runner import COMPARISONS, Evaluation, start
from src.ui.components.layout import detail_header
from src.ui.state import get_local_models, get_session, get_settings, selected_model
from src.ui.visualizations.evaluation import MARK, answers, cost, scores

RESULTS = "evaluation_results"

settings = get_settings()
session = get_session(settings)
results: dict[str, Evaluation] = st.session_state.setdefault(RESULTS, {})
running = next((item for item in results.values() if item.status == "running"), None)


def setup(comparison_id: str) -> None:
    comparison = COMPARISONS[comparison_id]
    chosen = comparison.questions()
    model = selected_model(settings)
    note, go = st.columns([5, 2], vertical_alignment="center")
    note.caption(
        f"{comparison.explanation} {len(chosen)} questions, {len(METRICS)} marks for each answer. It uses your API "
        f"balance. Agents can need many calls, but each answer stops at about {settings.run_tokens:,} tokens."
    )
    blocked = (
        model == DEMO_MODEL or missing_key(model, settings) or missing_key(settings.utility_model, settings)
    )
    if go.button(
        "Run the test",
        type="primary",
        disabled=bool(blocked) or running is not None,
        key=f"run_{comparison_id}",
        width="stretch",
    ):
        try:
            results[comparison_id] = start(comparison_id, chosen, model, settings, get_local_models(settings))
        except ModelConfigError as error:
            st.error(str(error))
        else:
            st.rerun()
    if blocked:
        st.info("This needs a real model. Pick one in the workspace and check that its key is set.")
    with st.expander(f"Golden dataset: {len(chosen)} questions with their right answers"):
        table = [
            {"Question": item.question, "Golden answer": item.answer, "Said earlier": item.setup}
            for item in chosen
        ]
        if not comparison.long_chat:
            table = [{k: v for k, v in line.items() if k != "Said earlier"} for line in table]
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("To change them, edit `data/evaluation/questions.json`.")


def progress(evaluation: Evaluation) -> None:
    def body() -> None:
        if evaluation.status != "running":
            st.rerun()
        done = len(evaluation.rows)
        st.progress(done / evaluation.planned, f"{done} of {evaluation.planned}. {evaluation.current}")
        if st.button("Stop the test", disabled=evaluation.cancel.is_set()):
            evaluation.cancel.set()
            st.rerun()

    st.fragment(body, run_every=1.0)()


def show(comparison_id: str, evaluation: Evaluation) -> None:
    arms = [arm.name for arm in COMPARISONS[comparison_id].arms]
    rows = list(evaluation.rows)
    if evaluation.status == "failed":
        st.error(evaluation.error or "The test stopped because of an error.")
    if evaluation.status == "cancelled":
        st.warning("You stopped this test. The finished questions are below.")
    if not rows:
        return
    if not evaluation.has_vectors:
        st.warning(
            "The embedding model is not downloaded, so every search used keywords only. "
            "This is not a fair test of vector search."
        )
    for arm in arms:
        mine = [row for row in rows if row.arm == arm]
        if not mine:
            continue
        st.markdown(f"**{arm}**")
        for column, metric in zip(st.columns(len(METRICS)), METRICS, strict=True):
            good, marked = scores(mine)[metric.id]
            column.metric(
                metric.name,
                f"{good / marked:.0%}" if marked else "–",
                help=f"Compares {metric.compares}. {good} of {marked} answers passed.",
                border=True,
            )
        st.caption(cost(mine))
    if evaluation.judge_name == evaluation.model_name:
        st.caption("The marks come from the same model that wrote the answers, so they may be too kind.")
    st.markdown("**Every answer**")
    st.dataframe(
        answers(rows),
        hide_index=True,
        width="stretch",
        column_config={"Time (s)": st.column_config.NumberColumn(format="%.1f")},
    )
    st.download_button("Export as CSV", export(evaluation), f"contextlab_{comparison_id}.csv", "text/csv")
    for row in rows:
        marks = " ".join(MARK[row.passed(metric.id)] for metric in METRICS)
        with st.expander(f"{marks} · {row.arm} · {row.question}"):
            reply, judged = st.columns(2, gap="large")
            with reply:
                st.caption("Answer")
                st.text(session.redactor.text(row.reply) or row.error or "No answer.")
                st.caption("Golden answer")
                st.text(row.expected)
            with judged:
                for metric in METRICS:
                    st.caption(f"{MARK[row.passed(metric.id)]} {metric.name}")
                    found = row.grades.get(metric.id)
                    st.text(found.reason if found else "Not marked.")
                for problem in row.problems:
                    st.text(f"Word check: {problem}")


def export(evaluation: Evaluation) -> str:
    file = io.StringIO()
    lines = []
    for row in evaluation.rows:
        line = row.model_dump(exclude={"grades"})
        for metric in METRICS:
            found = row.grades.get(metric.id)
            line[metric.id] = found.passed if found else ""
            line[f"{metric.id}_reason"] = found.reason if found else ""
        # A spreadsheet would run a cell that starts like a formula, and replies are not trusted text.
        lines.append(
            {k: f"'{v}" if isinstance(v, str) and v[:1] in "=+-@\t" and v else v for k, v in line.items()}
        )
    names = list(dict.fromkeys(name for line in lines for name in line))
    writer = csv.DictWriter(file, names)
    writer.writeheader()
    writer.writerows(lines)
    return file.getvalue()


detail_header("Evaluation", "Four RAG metrics on a small golden dataset.")
st.markdown("\n".join(f"- **{metric.name}** compares {metric.compares}." for metric in METRICS))
st.caption(
    f"The questions are about {len(documents())} invented documents, one with a planted attack. "
    "The set is small, so small differences mean nothing."
)
for tab, comparison_id in zip(
    st.tabs([comparison.title for comparison in COMPARISONS.values()]), COMPARISONS, strict=True
):
    with tab:
        setup(comparison_id)
        evaluation = results.get(comparison_id)
        if evaluation and evaluation.status == "running":
            progress(evaluation)
        elif evaluation:
            show(comparison_id, evaluation)
