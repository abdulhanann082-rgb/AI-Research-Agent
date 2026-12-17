"""Extract text from user-uploaded documents (PDF, DOCX, TXT, MD)."""
import io
from itertools import islice
from pathlib import Path

MAX_CHARS = 200_000
MAX_PDF_PAGES = 300
SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


class DocumentError(ValueError):
    """The uploaded file could not be read."""


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise DocumentError(f"{filename}: unsupported type '{ext}'. Use PDF, DOCX, TXT or MD.")
    try:
        if ext == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            text = "\n".join((page.extract_text() or "") for page in islice(reader.pages, MAX_PDF_PAGES))
        elif ext == ".docx":
            import docx

            d = docx.Document(io.BytesIO(data))
            parts = [p.text for p in d.paragraphs]
            for table in d.tables:
                for row in table.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
            text = "\n".join(parts)
        else:
            text = data.decode("utf-8", errors="ignore")
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"{filename}: could not be read ({exc})")

    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if len(text) < 20:
        raise DocumentError(f"{filename}: no extractable text (scanned PDF or empty file?)")
    return text[:MAX_CHARS]
