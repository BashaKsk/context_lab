from src.ui.components.layout import coming_in_phase, detail_header

detail_header("Retrieval", "Upload documents, see how they are split, and test search on its own.")
coming_in_phase(
    2,
    [
        "Upload PDF, Markdown and text files",
        "Compare fixed-size, recursive, semantic and parent-child chunking",
        "Preview chunks with their metadata",
        "Choose a FLAT, HNSW or IVFFlat index",
        "See why each result ranked where it did",
    ],
)
