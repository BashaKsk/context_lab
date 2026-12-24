"""Stand-ins for the local models, and small documents. Nothing here downloads or calls anything."""

import hashlib
from types import SimpleNamespace

import numpy as np

from src.rag.indexing import keywords
from src.rag.ingestion import parse_document
from src.rag.models import unit_rows

DIMENSIONS = 256


class WordEmbedder:
    """Texts that share words get similar vectors. Good enough to test the wiring, not the quality."""

    def __init__(self):
        self.embedded = 0

    def documents(self, texts):
        self.embedded += len(texts)
        rows = np.zeros((len(texts), DIMENSIONS), dtype="float32")
        for row, text in zip(rows, texts, strict=True):
            for word in keywords(text):
                row[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS] += 1
        return unit_rows(rows)

    def query(self, text):
        return self.documents([text])[0]


class LengthReranker:
    """Prefers the shortest text, so a changed order is easy to predict."""

    def scores(self, query, texts):
        return [-float(len(text)) for text in texts]


def fake_models(embedder=None, reranker=None):
    return SimpleNamespace(embedder=lambda: embedder, reranker=lambda: reranker, missing=[])


def markdown(name="guide.md", text="# Guide\n\nHello there."):
    return parse_document(name, text.encode())


def make_pdf(pages):
    """A small, valid PDF with one line of text on each page. An empty string makes a blank page."""
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    kids = []
    for text in pages:
        content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objects)} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    body, offsets = b"%PDF-1.4\n", []
    for number, item in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{item}\nendobj\n".encode()
    table = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    end = f"xref\n0 {size}\n0000000000 65535 f \n{table}trailer\n<< /Size {size} /Root 1 0 R >>\n"
    return body + f"{end}startxref\n{len(body)}\n%%EOF\n".encode()
