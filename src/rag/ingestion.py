"""Turns uploaded bytes into text that remembers its pages and headings."""

import hashlib
import io
import logging
import re
from pathlib import PurePath

from src.schemas.rag import Section, SourceDocument

MAX_PAGES = 2_000
MAX_CHARACTERS = 10_000_000
MEDIA_TYPES = {".pdf": "pdf", ".md": "markdown", ".markdown": "markdown", ".txt": "text"}

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")

logging.getLogger("pypdf").setLevel(logging.ERROR)  # it warns about every small PDF defect


class DocumentError(Exception):
    """A file we cannot use. The message is written for the person who uploaded it."""


def parse_document(name: str, data: bytes) -> SourceDocument:
    name = PurePath(name.replace("\\", "/")).name
    media_type = MEDIA_TYPES.get(PurePath(name).suffix.lower())
    if media_type is None:
        raise DocumentError(f"{name}: only PDF, Markdown and text files are supported.")
    notes: list[str] = []
    pages = None
    if media_type == "pdf":
        text, sections, pages, notes = _read_pdf(name, data)
    else:
        text = _decode(name, data)
        sections = _markdown_sections(text) if media_type == "markdown" else [Section(start=0)]
    if not text.strip():
        raise DocumentError(f"{name}: the file has no text.")
    if len(text) > MAX_CHARACTERS:
        raise DocumentError(f"{name}: the file has more than {MAX_CHARACTERS:,} characters.")
    digest = hashlib.sha256(data).hexdigest()
    return SourceDocument(
        id=f"doc_{hashlib.sha256(name.encode() + data).hexdigest()[:12]}",
        name=name,
        media_type=media_type,
        sha256=digest,
        size_bytes=len(data),
        pages=pages,
        text=text,
        sections=tuple(sections),
        notes=tuple(notes),
    )


def _decode(name: str, data: bytes) -> str:
    if b"\x00" in data[:4096]:
        raise DocumentError(f"{name}: this does not look like a text file.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _markdown_sections(text: str) -> list[Section]:
    """One section per heading. A # inside a code block is not a heading."""
    sections = [Section(start=0)]
    path: list[tuple[int, str]] = []
    fence: str | None = None
    position = 0
    for line in text.splitlines(keepends=True):
        if marker := _FENCE.match(line):
            if fence is None:
                fence = marker[1]
            elif marker[1][0] == fence[0] and len(marker[1]) >= len(fence):
                fence = None
        elif fence is None and (heading := _HEADING.match(line.rstrip("\n"))):
            level = len(heading[1])
            path = [item for item in path if item[0] < level] + [(level, heading[2])]
            sections.append(Section(start=position, heading_path=tuple(title for _, title in path)))
        position += len(line)
    return sections


def _read_pdf(name: str, data: bytes) -> tuple[str, list[Section], int, list[str]]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        # Many PDFs are encrypted with an empty password, which any reader opens.
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError(f"{name}: the PDF is protected by a password.")
        count = len(reader.pages)
        if count > MAX_PAGES:
            raise DocumentError(f"{name}: the PDF has more than {MAX_PAGES:,} pages.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except DocumentError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, IndexError, AttributeError, OSError) as error:
        raise DocumentError(f"{name}: the PDF is damaged and cannot be read.") from error
    except (RecursionError, NotImplementedError) as error:
        raise DocumentError(f"{name}: the PDF uses a feature this app cannot read.") from error

    empty = [number for number, text in enumerate(pages, 1) if not text.strip()]
    if len(empty) == count:
        raise DocumentError(f"{name}: no text found. Scanned PDFs need OCR, which this app does not have.")
    notes = [f"{len(empty)} of {count} pages have no text and are not searchable."] if empty else []
    sections, parts, position = [], [], 0
    for number, text in enumerate(pages, 1):
        sections.append(Section(start=position, page=number))
        parts.append(text)
        position += len(text) + 2
    return "\n\n".join(parts), sections, count, notes
