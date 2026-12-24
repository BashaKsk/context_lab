import csv
import io

import streamlit as st

from src.config.models import DEMO_MODEL, ModelConfigError, missing_key
from src.evaluation.dataset import documents
from src.evaluation.runner import COMPARISONS, Evaluation, expected_calls, start
from src.ui.components.layout import detail_header
from src.ui.state import get_local_models, get_session, get_settings, selected_model
from src.ui.visualizations.evaluation import correct_figure, failures, summary

RESULTS = "evaluation_results"

settings = get_settings()
session = get_session(settings)
results: dict[str, Evaluation] = st.session_state.setdefault(RESULTS, {})
running = next((item for item in results.values() if item.status == "running"), None)


def setup(comparison_id: str) -> None:
    comparison = COMPARISONS[comparison_id]
    st.caption(comparison.explanation)
    available = comparison.questions()
    model = selected_model(settings)
    how_many, estimate, go = st.columns([2, 3, 2], vertical_alignment="bottom")
    choice = how_many.segmented_control(
        "Questions", ["Quick, 5", f"All {len(available)}"], default="Quick, 5", key=f"size_{comparison_id}"
    )
    everything = bool(choice) and choice.startswith("All")
    chosen = [item for item in available if everything or item.id in comparison.quick]
    fewest, most = expected_calls(comparison, len(chosen))
    expected = f"{fewest} to at most {most}" if fewest != most else str(fewest)
    estimate.caption(f"About {expected} calls to {model.partition(':')[2]}. This uses your API balance.")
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
    chart, note = st.columns([3, 2], gap="large")
    with chart:
        st.markdown("**Correct answers**")
        st.plotly_chart(correct_figure(arms, rows), width="stretch", config={"displayModeBar": False})
    with note:
        st.markdown("**How to read this**")
        st.caption(
            "The thin line shows where the real score probably lies. When two lines overlap a lot, the test cannot "
            "say which approach is better. For agents, passages are listed in the order they were found, "
            "so their MRR is not comparable with the others."
        )
        if evaluation.judge_name == evaluation.model_name:
            st.caption("The judge is the same model that wrote the answers, so it may be too kind.")
        checked = evaluation.agreed
        agreement = f"{sum(checked.values()) / len(checked):.0%}" if checked else "not known"
        st.caption(
            f"You checked {len(checked)} marks. Agreement with the judge: {agreement}. Aim for 10 or more."
        )
    percent = {
        name: st.column_config.NumberColumn(format="percent")
        for name in ("Correct", "Supported", "Found evidence", "Precision")
    }
    numbers = {
        name: st.column_config.NumberColumn(format=form)
        for name, form in {
            "MRR": "%.2f", "Median time (s)": "%.1f", "95% within (s)": "%.1f",
            "Tokens in": "%.0f", "Tokens out": "%.0f", "Model calls": "%.1f",
        }.items()
    }  # fmt: skip
    st.dataframe(summary(arms, rows), hide_index=True, width="stretch", column_config={**percent, **numbers})
    st.markdown("**What went wrong**")
    st.dataframe(failures(arms, rows), hide_index=True, width="stretch")
    st.markdown("**Every answer**")
    st.download_button("Export as CSV", export(evaluation), f"contextlab_{comparison_id}.csv", "text/csv")
    for row in rows:
        mark = {"yes": "✓", "partly": "◐", "no": "✕", None: "–"}[row.correct]
        with st.expander(
            f"{mark} {row.arm} · {row.question} · {row.seconds:.1f} s · {row.input_tokens:,} tokens in"
        ):
            reply, judged = st.columns(2, gap="large")
            with reply:
                st.caption("Reply")
                st.text(session.redactor.text(row.reply) or row.error or "No reply.")
            with judged:
                st.caption("Expected")
                st.text(row.expected)
                st.caption("The judge")
                st.text(f"Correct: {row.correct or 'not marked'}. {row.reason}")
                for problem in row.problems:
                    st.text(f"Word check: {problem}")
                if row.correct:
                    before = {True: "Yes", False: "No"}.get(evaluation.agreed.get(row.key))
                    answer = st.radio(
                        "Do you agree with the judge?",
                        ["Yes", "No"],
                        index=["Yes", "No"].index(before) if before else None,
                        horizontal=True,
                        key=f"agree_{comparison_id}_{id(evaluation)}_{row.key}",
                    )
                    if answer and answer != before:
                        evaluation.agreed[row.key] = answer == "Yes"
                        st.rerun()


def export(evaluation: Evaluation) -> str:
    file = io.StringIO()
    lines = []
    for row in evaluation.rows:
        line = row.model_dump(exclude={"retrieval"})
        line |= {
            f"retrieval_{k}": v for k, v in (row.retrieval.model_dump() if row.retrieval else {}).items()
        }
        line["person_agrees"] = evaluation.agreed.get(row.key, "")
        # A spreadsheet would run a cell that starts like a formula, and replies are not trusted text.
        lines.append(
            {k: f"'{v}" if isinstance(v, str) and v[:1] in "=+-@\t" and v else v for k, v in line.items()}
        )
    names = list(dict.fromkeys(name for line in lines for name in line))
    writer = csv.DictWriter(file, names)
    writer.writeheader()
    writer.writerows(lines)
    return file.getvalue()


detail_header("Evaluation", "Measure which approach really works better.")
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
