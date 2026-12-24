import io

import pytest
from pypdf import PdfReader, PdfWriter

from src.rag.chunking import chunk_document
from src.rag.ingestion import DocumentError, parse_document
from src.schemas.rag import ChunkingOptions, ChunkingStrategy
from tests.rag.helpers import WordEmbedder, make_pdf, markdown

LONG = "# Top\n\n" + "\n\n".join(
    f"## Part {n}\n\n" + " ".join(f"Sentence {n}.{m} talks about topic{n} in detail." for m in range(30))
    for n in range(6)
)


def test_markdown_headings_become_a_path_and_code_is_ignored():
    document = markdown(text="# A\ntext\n## B\n```\n# not a heading\n```\n## C\n# D\n")
    assert [section.heading_path for section in document.sections] == [
        (),
        ("A",),
        ("A", "B"),
        ("A", "C"),
        ("D",),
    ]


def test_pdf_pages_are_kept_and_empty_ones_are_reported():
    document = parse_document("a.pdf", make_pdf(["First page about cats", "", "Third page about dogs"]))
    assert document.pages == 3
    assert "1 of 3 pages have no text" in document.notes[0]
    chunks, _ = chunk_document(document, ChunkingOptions(size=200, overlap=0, strategy="fixed"))
    assert chunks[0].page == 1
    [section] = [item for item in document.sections if item.page == 3]
    assert document.text[section.start :].startswith("Third page")


def locked_pdf():
    writer = PdfWriter()
    writer.append(PdfReader(io.BytesIO(make_pdf(["secret"]))))
    writer.encrypt("a-test-password", algorithm="RC4-128")
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.mark.parametrize(
    "name, data, message",
    [
        ("a.docx", b"x", "only PDF, Markdown and text"),
        ("a.txt", b"  \n ", "no text"),
        ("a.txt", b"\x00\x01\x02", "does not look like a text file"),
        ("a.pdf", b"", "damaged"),
        ("a.pdf", b"this is not a pdf", "damaged"),
        ("scan.pdf", make_pdf(["", ""]), "need OCR"),
        ("locked.pdf", locked_pdf(), "protected by a password"),
    ],
)
def test_unusable_files_are_explained(name, data, message):
    with pytest.raises(DocumentError, match=message):
        parse_document(name, data)


def test_text_encodings_and_paths_in_names():
    assert parse_document("a.txt", "\ufeffcafé\r\nx".encode()).text == "café\nx"
    assert parse_document("a.txt", "café".encode("cp1252")).text == "café"
    assert parse_document("../../etc/notes.txt", b"x").name == "notes.txt"


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_every_chunk_is_an_exact_piece_of_the_document(strategy):
    document = markdown(text=LONG)
    options = ChunkingOptions(strategy=strategy, size=500, overlap=100, parent_size=1500)
    chunks, parents = chunk_document(document, options, WordEmbedder().documents)
    assert len(chunks) > 5
    for chunk in [*chunks, *parents]:
        assert document.text[chunk.start : chunk.start + len(chunk.text)] == chunk.text
        assert len(chunk.text) <= (1500 if chunk in parents else 500)
    covered = set()
    for chunk in chunks:
        covered |= set(range(chunk.start, chunk.start + len(chunk.text)))
    assert all(char.isspace() for index, char in enumerate(document.text) if index not in covered)
    again, _ = chunk_document(document, options, WordEmbedder().documents)
    assert [chunk.id for chunk in again] == [chunk.id for chunk in chunks]
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_fixed_chunks_overlap():
    document = markdown("a.txt", "abcdefghij" * 100)
    chunks, _ = chunk_document(document, ChunkingOptions(strategy="fixed", size=400, overlap=100))
    assert [chunk.start for chunk in chunks] == [0, 300, 600]


def test_chunk_knows_its_heading():
    chunks, _ = chunk_document(markdown(text=LONG), ChunkingOptions(size=500, overlap=0))
    chunk = next(chunk for chunk in chunks if "Sentence 3.9 " in chunk.text)
    assert chunk.heading_path == ("Top", "Part 3")


def test_semantic_chunks_break_where_the_topic_changes():
    cats = " ".join("Cats purr softly near warm windows." for _ in range(6))
    tax = " ".join("Tax forms require invoice numbers yearly." for _ in range(6))
    chunks, _ = chunk_document(
        markdown("a.txt", f"{cats} {tax}"),
        ChunkingOptions(strategy="semantic", size=2000),
        WordEmbedder().documents,
    )
    assert len(chunks) > 1
    assert "Tax" not in chunks[0].text and "Cats" not in chunks[-1].text


def test_children_point_to_the_parent_that_contains_them():
    options = ChunkingOptions(strategy="parent_child", size=300, overlap=50, parent_size=1200)
    children, parents = chunk_document(markdown(text=LONG), options)
    by_id = {parent.id: parent for parent in parents}
    assert all(child.text in by_id[child.parent_id].text for child in children)


@pytest.mark.parametrize(
    "values", [{"size": 400, "overlap": 300}, {"strategy": "parent_child", "size": 1000, "parent_size": 900}]
)
def test_impossible_sizes_are_refused(values):
    with pytest.raises(ValueError):
        ChunkingOptions(**values)
