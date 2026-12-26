"""Documents as text: PDF, Word, PowerPoint, Excel, HTML, Markdown, plain text and web pages.

``markitdown`` reads them where it is installed, and ``docling`` where OCR is asked for. Without
either, the standard library reads everything but PDF, and ``pypdf`` reads that if it is there.
"""

from __future__ import annotations

import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

from actuator.data.rows.types import DataRefusal
from actuator.errors import install_command
from actuator.net.http import PostSendHTTPError, pinned_request
from actuator.net.ssrf import sanitize_url_for_error

SUFFIXES = (".pdf", ".docx", ".md", ".markdown", ".txt", ".html", ".htm", ".pptx", ".xlsx")
_HTML = (".html", ".htm")
_TEXT = (".md", ".markdown", ".txt")
_OFFICE = {
    ".docx": "a Word document",
    ".pptx": "a PowerPoint file",
    ".xlsx": "an Excel workbook",
}
_OFFICE_TYPE = "application/vnd.openxmlformats-officedocument."
_SERVED_AS = {
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "application/pdf": ".pdf",
    f"{_OFFICE_TYPE}wordprocessingml.document": ".docx",
    f"{_OFFICE_TYPE}presentationml.presentation": ".pptx",
    f"{_OFFICE_TYPE}spreadsheetml.sheet": ".xlsx",
}
_MOST_URL_BYTES = 10 * 1024 * 1024
_MOST_XML_BYTES = 50 * 1024 * 1024


# -- HTML -----------------------------------------------------------------------------------------


class _PageText(HTMLParser):
    HIDDEN = frozenset(("script", "style", "noscript", "template", "svg"))
    BLOCK = re.compile(
        "p|div|section|article|main|header|footer|aside|nav|title|[uo]l|li|tr|table|h[1-6r]|"
        "blockquote|pre|d[td]"
    )
    INLINE = {"br": "\n", "td": " | ", "th": " | "}

    def __init__(self) -> None:
        super().__init__()
        self.hidden = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: object) -> None:
        self.hidden += tag in self.HIDDEN
        self.handle_data("\n\n" if self.BLOCK.fullmatch(tag) else self.INLINE.get(tag, ""))

    def handle_endtag(self, tag: str) -> None:
        if tag in self.HIDDEN:
            self.hidden = max(0, self.hidden - 1)
        elif self.BLOCK.fullmatch(tag):
            self.handle_data("\n\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def _html_text(page: str) -> str:
    parser = _PageText()
    parser.feed(page)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).split("\n"))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


# -- office files ---------------------------------------------------------------------------------


class _OfficeFile(zipfile.ZipFile):
    """An office file's XML parts, of which no more is unpacked than a real one would hold."""

    left = _MOST_XML_BYTES

    def xml(self, part: str) -> ET.Element:
        with self.open(part) as file:
            data = file.read(self.left + 1)
        self.left -= len(data)
        if self.left < 0:
            raise DataRefusal(f"{self.filename}: its XML is over the {_MOST_XML_BYTES} byte limit")
        return ET.fromstring(data)

    def numbered(self, folder: str, missing: str) -> Iterator[tuple[int, ET.Element]]:
        """The parts ``<folder>1.xml``, ``<folder>2.xml``, … in the order of their numbers."""
        matches = (re.fullmatch(rf"{folder}(\d+)\.xml", name) for name in self.namelist())
        parts = sorted((int(found[1]), found[0]) for found in matches if found)
        if not parts:
            raise DataRefusal(f"{self.filename}: {missing}")
        for at, (_, name) in enumerate(parts, 1):
            yield at, self.xml(name)


def _all(element: ET.Element, tag: str) -> Iterator[ET.Element]:
    return element.iterfind(f".//{{*}}{tag}")


def _words(element: ET.Element) -> str:
    return "".join(text.text or "" for text in _all(element, "t")).strip()


def _paragraphs(part: ET.Element) -> list[str]:
    return [text for text in (_words(p) for p in _all(part, "p")) if text]


def _cell(cell: ET.Element, shared: list[str]) -> str:
    kind = cell.get("t")
    if kind == "inlineStr":
        return _words(cell)
    value = (cell.findtext("{*}v") or "").strip()
    if kind == "s" and value.isdecimal() and int(value) < len(shared):
        return shared[int(value)]
    return value


def _office_text(path: Path, suffix: str) -> str:
    with _OfficeFile(path) as file:
        names = file.namelist()
        if suffix == ".docx":
            if "word/document.xml" not in names:
                raise DataRefusal(f"{path}: not a valid DOCX archive (missing word/document.xml)")
            return "\n\n".join(_paragraphs(file.xml("word/document.xml")))
        blocks = []
        if suffix == ".pptx":
            missing = "not a valid PPTX archive (no slides found)"
            for number, slide in file.numbered("ppt/slides/slide", missing):
                blocks.append((f"## Slide {number}", _paragraphs(slide)))
        else:
            strings = "xl/sharedStrings.xml"
            shared = [_words(s) for s in _all(file.xml(strings), "si")] if strings in names else []
            missing = "not a valid XLSX archive (no worksheets found)"
            for number, sheet in file.numbered("xl/worksheets/sheet", missing):
                rows = ([_cell(cell, shared) for cell in _all(r, "c")] for r in _all(sheet, "row"))
                blocks.append((f"## Sheet {number}", [" | ".join(row) for row in rows if any(row)]))
        return "\n\n".join("\n".join([title, *lines]) for title, lines in blocks if lines)


# -- one file -------------------------------------------------------------------------------------


def _with_docling(file: Path) -> str:
    try:
        from docling import document_converter
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
    except ImportError:
        raise DataRefusal(
            "OCR and table extraction (--use-ocr) requires docling, which is not installed. "
            "Install it with: pip install docling",
            code="addon_missing",
            facts={"package": "docling"},
            remedies=({"command": "pip install docling"},),
        ) from None
    scanned = document_converter.PdfFormatOption(
        pipeline_options=PdfPipelineOptions(do_ocr=True, do_table_structure=True)
    )
    converter = document_converter.DocumentConverter(format_options={InputFormat.PDF: scanned})
    try:
        return converter.convert(str(file)).document.export_to_markdown()
    except Exception as exc:
        raise DataRefusal(
            f"{file}: docling could not read it: {' '.join(str(exc).split())}"
        ) from None


def _with_markitdown(file: Path) -> str | None:
    try:
        from markitdown import MarkItDown, MarkItDownException
    except ImportError:
        return None
    try:
        return MarkItDown().convert(file).markdown.strip() or None
    except (MarkItDownException, OSError) as exc:
        if file.suffix.lower() != ".pdf":
            return None
        raise DataRefusal(f"{file} is not readable: {' '.join(str(exc).split())}") from None


def _with_pypdf(file: Path) -> str | None:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError:
        return None
    try:
        pages = [(page.extract_text() or "").strip() for page in PdfReader(file).pages]
    except (PyPdfError, OSError, ValueError) as exc:
        raise DataRefusal(f"{file}: could not be read as a PDF: {exc}") from None
    return "\n\n".join(filter(None, pages))


def _read_file_text(file: Path, *, use_ocr: bool = False) -> str:
    """The text of one file."""
    suffix = file.suffix.lower()
    if use_ocr and suffix not in _TEXT:
        return _with_docling(file)
    text = _with_markitdown(file)
    if text is not None:
        return text
    if suffix in (*_TEXT, *_HTML):
        try:
            held = file.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            kind = "HTML" if suffix in _HTML else "UTF-8 text"
            raise DataRefusal(f"{file}: could not be read as {kind}: {exc}") from None
        return _html_text(held) if suffix in _HTML else held.strip()
    if suffix in _OFFICE:
        try:
            return _office_text(file, suffix)
        except (zipfile.BadZipFile, ET.ParseError, OSError) as exc:
            raise DataRefusal(f"{file}: could not be read as {_OFFICE[suffix]}: {exc}") from None
    text = _with_pypdf(file) if suffix == ".pdf" else None
    if text is None:
        command = install_command("documents")
        raise DataRefusal(
            f"{file}: reading {suffix} documents needs markitdown, which comes with the documents "
            f"extra: {command}",
            code="addon_missing",
            facts={"addon": "documents"},
            remedies=({"addon": "documents"}, {"command": command}),
        )
    return text


# -- documents ------------------------------------------------------------------------------------


def _url_text(url: str, *, allow_urls: bool, use_ocr: bool) -> str:
    if not allow_urls:
        raise DataRefusal(
            f"{url}: pass --allow-urls to fetch documents from the web", code="refused"
        )
    try:
        page = pinned_request(
            "GET",
            url,
            headers={"User-Agent": "ActuatorDocumentIntake/1.0"},
            timeout=30.0,
            max_bytes=_MOST_URL_BYTES,
            max_redirects=5,
            error_cls=DataRefusal,
        )
    except DataRefusal:
        raise
    except (PostSendHTTPError, OSError) as exc:
        raise DataRefusal(f"{sanitize_url_for_error(url)}: network error: {exc}") from None
    if not 200 <= page.status < 300:
        raise DataRefusal(f"{page.safe_url}: HTTP error {page.status}: {page.reason}")
    served = page.headers.get("content-type", "").split(";")[0].strip().lower()
    named = Path(urlsplit(page.final_url or url).path).suffix.lower()
    suffix = _SERVED_AS.get(served) or (named if named in SUFFIXES else ".txt")
    if suffix in (*_HTML, *_TEXT):
        held = page.body.decode("utf-8", errors="replace")
        text = _html_text(held) if suffix in _HTML else held.strip()
    else:
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, f"document{suffix}")
            file.write_bytes(page.body)
            text = _read_file_text(file, use_ocr=use_ocr).strip()
    if not text:
        raise DataRefusal(f"{url}: no readable text was extracted from the URL")
    return text


def read_documents(
    source: str, *, use_ocr: bool = False, allow_urls: bool = False
) -> list[tuple[str, str]]:
    """The name and text of a document, of each in a folder, or of the page at a URL."""
    if source.strip().lower().startswith(("http://", "https://")):
        url = source.strip()
        return [(url, _url_text(url, allow_urls=allow_urls, use_ocr=use_ocr))]
    path = Path(source).expanduser()
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
        if not files:
            raise DataRefusal(
                f"{path}: holds no {', '.join(SUFFIXES)} file; put the documents in it, or name one"
            )
    elif not path.is_file():
        raise DataRefusal(f"{path}: no such file or folder")
    elif path.suffix.lower() not in SUFFIXES:
        kind = path.suffix or "a file with no extension"
        raise DataRefusal(f"{path}: reads {', '.join(SUFFIXES)} documents, not {kind}")
    else:
        files = [path]
    texts = [(file.name, _read_file_text(file, use_ocr=use_ocr).strip()) for file in files]
    kept = [(name, text) for name, text in texts if text]
    if not kept:
        raise DataRefusal(f"{source}: no text could be read from it")
    return kept
