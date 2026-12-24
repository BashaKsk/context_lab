from src.ui.components.layout import coming_in_phase, detail_header

detail_header("Evaluation", "Measure which approach really works better.")
coming_in_phase(
    7,
    [
        "Compare vanilla, advanced and agentic RAG",
        "Compare context engineering on and off",
        "Accuracy, retrieval quality, latency and token use",
    ],
)
