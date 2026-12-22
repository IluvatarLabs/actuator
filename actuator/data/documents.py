"""Documents as text: PDF, Word, PowerPoint, Excel, HTML, Markdown, plain text, and safe URLs.

Uses ``markitdown`` when installed, optional ``docling`` when ``use_ocr=True``, and pure-stdlib
extractors for plain text, Markdown, HTML, and OOXML archives (``.docx``, ``.pptx``, ``.xlsx``).
URL intake is opt-in (``allow_urls=True``) and delegates all SSRF validation and DNS-pinned
connections to canonical :mod:`actuator.net.ssrf`.
"""

from __future__ import annotations

import http.client
import importlib
import re
import ssl
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from html.parser import HTMLParser
from pathlib import Path

from actuator.data.connectors.http_pinned import read_bounded_body
from actuator.data.rows import DataRefusal
from actuator.net.ssrf import (
    REDIRECT_STATUSES,
    SSRFError,
    open_pinned_connection,
    validate_redirect_target,
    validate_url_target,
)

__all__ = [
    "MAX_URL_BYTES",
    "SUFFIXES",
    "URL_TIMEOUT_SECONDS",
    "extract_html_text",
    "fetch_url_text",
    "read_documents",
    "texts",
    "validate_url_safe",
]

SUFFIXES = (".pdf", ".docx", ".md", ".markdown", ".txt", ".html", ".htm", ".pptx", ".xlsx")
MAX_URL_BYTES = 10 * 1024 * 1024
URL_TIMEOUT_SECONDS = 30.0
MAX_URL_REDIRECTS = 5
_MAX_OOXML_UNCOMPRESSED_BYTES = 50 * 1024 * 1024

_SKIP_HTML_TAGS = frozenset({"script", "style", "noscript", "template", "svg"})
_BLOCK_HTML_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "main",
        "header",
        "footer",
        "aside",
        "nav",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "ul",
        "ol",
        "tr",
        "table",
        "blockquote",
        "pre",
        "hr",
        "dt",
        "dd",
        "title",
    }
)
_CONTENT_TYPE_SUFFIX = {
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
}


class _TextHTMLParser(HTMLParser):
    """Minimal stdlib HTML-to-text extractor skipping script/style blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in _SKIP_HTML_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0:
            if lower == "br":
                self._parts.append("\n")
            elif lower in ("td", "th"):
                self._parts.append(" | ")
            elif lower in _BLOCK_HTML_TAGS:
                self._parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in _SKIP_HTML_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif self._skip_depth == 0 and lower in _BLOCK_HTML_TAGS:
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [" ".join(line.split()) for line in raw.split("\n")]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_html_text(html: str) -> str:
    """Extract readable plain text from an HTML string using only the Python standard library."""
    parser = _TextHTMLParser()
    parser.feed(html)
    parser.close()
    return parser.get_text()


def _is_url(value: str | Path) -> bool:
    return isinstance(value, str) and value.strip().lower().startswith(("http://", "https://"))


def validate_url_safe(url: str) -> str:
    """Validate that ``url`` is an HTTP(S) URL resolving strictly to public IP addresses."""
    try:
        validate_url_target(
            url,
            allow_loopback=False,
            allow_private=False,
            allowed_schemes=("http", "https"),
            resolve_dns=True,
        )
    except SSRFError as exc:
        raise DataRefusal(str(exc), code=exc.code, facts=exc.facts) from None
    return url.strip()


def _suffix_from_content_type(content_type: str, url: str) -> str:
    lower_ct = content_type.split(";", 1)[0].strip().lower()
    if lower_ct in _CONTENT_TYPE_SUFFIX:
        return _CONTENT_TYPE_SUFFIX[lower_ct]
    url_suffix = Path(urllib.parse.urlsplit(url).path).suffix.lower()
    if url_suffix in SUFFIXES:
        return url_suffix
    return ".html" if "html" in lower_ct else ".txt"


def fetch_url_text(
    url: str,
    *,
    allow_urls: bool = False,
    use_ocr: bool = False,
    max_bytes: int = MAX_URL_BYTES,
    timeout: float = URL_TIMEOUT_SECONDS,
    max_redirects: int = MAX_URL_REDIRECTS,
) -> str:
    """Fetch a public HTTP(S) URL via DNS-pinned SSRF checks and extract readable text."""
    if not allow_urls:
        raise DataRefusal(
            f"{url}: URL document intake is disabled by default; pass allow_urls=True "
            "(or --allow-urls) to fetch public HTTP(S) documents",
            code="refused",
        )
    if max_bytes < 1:
        raise DataRefusal("max_bytes must be a positive integer")

    current_url = url.strip()
    try:
        target = validate_url_target(
            current_url,
            allow_loopback=False,
            allow_private=False,
            allowed_schemes=("http", "https"),
            resolve_dns=True,
        )
    except SSRFError as exc:
        raise DataRefusal(str(exc), code=exc.code, facts=exc.facts) from None

    body = b""
    content_type = ""
    for hop in range(max_redirects + 1):
        headers = {
            "Host": target.host_header,
            "User-Agent": "ActuatorDocumentIntake/1.0",
            "Connection": "close",
        }
        conn = open_pinned_connection(target, timeout=timeout)
        try:
            conn.request("GET", target.path_and_query, headers=headers)
            response = conn.getresponse()
            if response.status in REDIRECT_STATUSES:
                location = response.getheader("Location")
                if not location:
                    raise DataRefusal(
                        (
                            f"{target.safe_url}: HTTP {response.status} redirect without "
                            "Location header"
                        )
                    )
                if hop >= max_redirects:
                    raise DataRefusal(f"{url}: exceeded maximum redirect hops ({max_redirects})")
                current_url = urllib.parse.urljoin(current_url, location.strip())
                try:
                    target = validate_redirect_target(
                        target.safe_url, location, allow_loopback=False, allow_private=False
                    )
                except SSRFError as exc:
                    raise DataRefusal(str(exc), code=exc.code, facts=exc.facts) from None
                continue
            if not (200 <= response.status < 300):
                raise DataRefusal(
                    f"{target.safe_url}: HTTP error {response.status}: {response.reason}"
                )
            content_type = str(response.getheader("Content-Type") or "")
            body = read_bounded_body(response, max_bytes=max_bytes, safe_url=target.safe_url)
            break
        except DataRefusal:
            raise
        except (http.client.HTTPException, ssl.SSLError, OSError) as exc:
            raise DataRefusal(f"{target.safe_url}: network error: {exc}") from None
        finally:
            conn.close()

    suffix = _suffix_from_content_type(content_type, current_url)
    if suffix in (".html", ".htm"):
        text = extract_html_text(body.decode("utf-8", errors="replace"))
    elif suffix in (".txt", ".md", ".markdown"):
        text = body.decode("utf-8", errors="replace").strip()
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / f"document{suffix}"
            tmp_path.write_bytes(body)
            text = _read_file_text(tmp_path, use_ocr=use_ocr)

    if not text.strip():
        raise DataRefusal(f"{url}: no readable text was extracted from the URL")
    return text.strip()


def _safe_zip_read(zf: zipfile.ZipFile, member: str, budget: list[int]) -> bytes:
    chunks: list[bytes] = []
    with zf.open(member, "r") as fh:
        while True:
            remaining = _MAX_OOXML_UNCOMPRESSED_BYTES - budget[0]
            chunk = fh.read(min(65536, max(remaining + 1, 1)))
            if not chunk:
                break
            budget[0] += len(chunk)
            if budget[0] > _MAX_OOXML_UNCOMPRESSED_BYTES:
                raise DataRefusal(
                    f"{zf.filename}: office document exceeds safe XML expansion limit "
                    f"({_MAX_OOXML_UNCOMPRESSED_BYTES} bytes)"
                )
            chunks.append(chunk)
    return b"".join(chunks)


def _xml_paragraphs(root: ET.Element) -> list[str]:
    paragraphs: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p") or elem.tag == "p":
            line = "".join(
                node.text
                for node in elem.iter()
                if (node.tag.endswith("}t") or node.tag == "t") and node.text
            ).strip()
            if line:
                paragraphs.append(line)
    return paragraphs


def _xml_trailing_index(name: str) -> int:
    match = re.search(r"(\d+)\.xml$", name)
    return int(match.group(1)) if match else 0


def _extract_docx_stdlib(path: Path) -> str:
    budget = [0]
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if "word/document.xml" not in zf.namelist():
                raise DataRefusal(f"{path}: not a valid DOCX archive (missing word/document.xml)")
            xml_bytes = _safe_zip_read(zf, "word/document.xml", budget)
        root = ET.fromstring(xml_bytes)
    except DataRefusal:
        raise
    except (zipfile.BadZipFile, ET.ParseError, OSError, KeyError) as exc:
        raise DataRefusal(f"{path}: could not be read as a Word document: {exc}") from None
    return "\n\n".join(_xml_paragraphs(root))


def _extract_pptx_stdlib(path: Path) -> str:
    budget = [0]
    try:
        with zipfile.ZipFile(path, "r") as zf:
            slides = sorted(
                (n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                key=_xml_trailing_index,
            )
            if not slides:
                raise DataRefusal(f"{path}: not a valid PPTX archive (no slides found)")
            blocks: list[str] = []
            for idx, slide_name in enumerate(slides, start=1):
                lines = _xml_paragraphs(ET.fromstring(_safe_zip_read(zf, slide_name, budget)))
                if lines:
                    blocks.append(f"## Slide {idx}\n" + "\n".join(lines))
    except DataRefusal:
        raise
    except (zipfile.BadZipFile, ET.ParseError, OSError, KeyError) as exc:
        raise DataRefusal(f"{path}: could not be read as a PowerPoint file: {exc}") from None
    return "\n\n".join(blocks)


def _extract_xlsx_cell(cell: ET.Element, shared_strings: Sequence[str]) -> str:
    cell_type = cell.attrib.get("t", "")
    if cell_type == "inlineStr":
        return "".join(
            node.text
            for node in cell.iter()
            if (node.tag.endswith("}t") or node.tag == "t") and node.text
        ).strip()
    v_node = next((node for node in cell if node.tag.endswith("}v") or node.tag == "v"), None)
    if v_node is None or v_node.text is None:
        return ""
    raw_v = v_node.text
    if cell_type == "s":
        try:
            return shared_strings[int(raw_v)].strip()
        except (ValueError, IndexError):
            return raw_v.strip()
    return raw_v.strip()


def _extract_xlsx_sheet(xml_bytes: bytes, shared_strings: Sequence[str]) -> list[str]:
    root = ET.fromstring(xml_bytes)
    row_lines: list[str] = []
    for row_el in root.iter():
        if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
            continue
        cells = [
            _extract_xlsx_cell(cell, shared_strings)
            for cell in row_el
            if cell.tag.endswith("}c") or cell.tag == "c"
        ]
        if any(cells):
            row_lines.append(" | ".join(cells))
    return row_lines


def _extract_xlsx_stdlib(path: Path) -> str:
    budget = [0]
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in names:
                ss_root = ET.fromstring(_safe_zip_read(zf, "xl/sharedStrings.xml", budget))
                shared_strings = [
                    "".join(
                        node.text
                        for node in si.iter()
                        if (node.tag.endswith("}t") or node.tag == "t") and node.text
                    )
                    for si in ss_root
                    if si.tag.endswith("}si") or si.tag == "si"
                ]
            sheets = sorted(
                (n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
                key=_xml_trailing_index,
            )
            if not sheets:
                raise DataRefusal(f"{path}: not a valid XLSX archive (no worksheets found)")
            blocks = [
                f"## Sheet {idx}\n" + "\n".join(rows)
                for idx, sheet_name in enumerate(sheets, start=1)
                if (
                    rows := _extract_xlsx_sheet(
                        _safe_zip_read(zf, sheet_name, budget), shared_strings
                    )
                )
            ]
    except DataRefusal:
        raise
    except (zipfile.BadZipFile, ET.ParseError, OSError, KeyError) as exc:
        raise DataRefusal(f"{path}: could not be read as an Excel workbook: {exc}") from None
    return "\n\n".join(blocks)


def _read_with_docling(file: Path) -> str:
    """Convert ``file`` using optional ``docling`` with OCR and table extraction enabled."""
    try:
        dc_mod = importlib.import_module("docling.document_converter")
        DocumentConverter = dc_mod.DocumentConverter
    except ImportError:
        raise DataRefusal(
            "OCR and table extraction (--use-ocr) requires docling, which is not installed. "
            "Install it with: pip install docling",
            code="addon_missing",
            facts={"package": "docling"},
            remedies=({"command": "pip install docling"},),
        ) from None

    try:
        converter = None
        if file.suffix.lower() == ".pdf":
            try:
                base_models = importlib.import_module("docling.datamodel.base_models")
                pipe_opts = importlib.import_module("docling.datamodel.pipeline_options")
                opts = pipe_opts.PdfPipelineOptions()
                if hasattr(opts, "do_ocr"):
                    opts.do_ocr = True
                if hasattr(opts, "do_table_structure"):
                    opts.do_table_structure = True
                converter = DocumentConverter(
                    format_options={
                        base_models.InputFormat.PDF: dc_mod.PdfFormatOption(pipeline_options=opts)
                    }
                )
            except (ImportError, AttributeError, TypeError, ValueError):
                converter = DocumentConverter()
        result = (converter or DocumentConverter()).convert(str(file))
        return str(getattr(result, "document", result).export_to_markdown())
    except DataRefusal:
        raise
    except Exception as exc:
        raise DataRefusal(
            f"{file}: docling OCR conversion failed: {' '.join(str(exc).split())}"
        ) from None


def _read_file_text(file: Path, *, use_ocr: bool = False) -> str:
    """Read a single local document file to plain text or Markdown."""
    suffix = file.suffix.lower()
    if use_ocr and suffix in (".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm"):
        return _read_with_docling(file)

    try:
        md_mod = importlib.import_module("markitdown")
    except ImportError:
        md_mod = None

    if md_mod is not None:
        md_err = getattr(md_mod, "MarkItDownException", OSError)
        try:
            text = md_mod.MarkItDown().convert(file).markdown
            if text and text.strip():
                return text.strip()
        except (md_err, OSError) as exc:
            if suffix not in (
                ".md",
                ".markdown",
                ".txt",
                ".html",
                ".htm",
                ".docx",
                ".pptx",
                ".xlsx",
            ):
                raise DataRefusal(
                    f"{file}: could not be read as a document: {' '.join(str(exc).split())}"
                ) from None

    if suffix in (".md", ".markdown", ".txt"):
        try:
            return file.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise DataRefusal(f"{file}: could not be read as UTF-8 text: {exc}") from None
    if suffix in (".html", ".htm"):
        try:
            return extract_html_text(file.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError) as exc:
            raise DataRefusal(f"{file}: could not be read as HTML: {exc}") from None
    if suffix == ".docx":
        return _extract_docx_stdlib(file)
    if suffix == ".pptx":
        return _extract_pptx_stdlib(file)
    if suffix == ".xlsx":
        return _extract_xlsx_stdlib(file)

    from actuator.errors import install_command

    raise DataRefusal(
        f"{file}: reading {suffix} documents needs markitdown, which comes with the documents "
        f"extra: {install_command('documents')}",
        code="addon_missing",
        facts={"addon": "documents"},
        remedies=({"addon": "documents"}, {"command": install_command("documents")}),
    )


def read_documents(
    source: str | Path | Sequence[str | Path],
    *,
    use_ocr: bool = False,
    allow_urls: bool = False,
    max_url_bytes: int = MAX_URL_BYTES,
    timeout: float = URL_TIMEOUT_SECONDS,
) -> list[tuple[str, str]]:
    """Read one document, a folder of documents, a URL, or a sequence of them."""
    items: Sequence[str | Path] = [source] if isinstance(source, (str, Path)) else list(source)
    if not items:
        raise DataRefusal("no document path or URL was provided")

    out: list[tuple[str, str]] = []
    for item in items:
        if _is_url(item):
            text = fetch_url_text(
                str(item),
                allow_urls=allow_urls,
                use_ocr=use_ocr,
                max_bytes=max_url_bytes,
                timeout=timeout,
            )
            if text.strip():
                out.append((str(item).strip(), text.strip()))
            continue

        path = Path(item).expanduser()
        if path.is_dir():
            files = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES
            )
            if not files:
                raise DataRefusal(
                    f"{path}: holds no document to read ({', '.join(SUFFIXES)} files); put the "
                    "documents in this folder, or name one file"
                )
        elif path.is_file():
            if path.suffix.lower() not in SUFFIXES:
                raise DataRefusal(
                    (
                        f"{path}: reads {', '.join(SUFFIXES)} documents, not "
                        f"{path.suffix or 'a file with no extension'}"
                    )
                )
            files = [path]
        else:
            raise DataRefusal(f"{path}: no such file or folder")

        for file in files:
            text = _read_file_text(file, use_ocr=use_ocr)
            if text.strip():
                out.append((file.name, text.strip()))

    if not out:
        raise DataRefusal(f"{source}: no text could be read from it")
    return out


def texts(
    path: str | Path | Sequence[str | Path],
    *,
    use_ocr: bool = False,
    allow_urls: bool = False,
    max_url_bytes: int = MAX_URL_BYTES,
    timeout: float = URL_TIMEOUT_SECONDS,
) -> list[str]:
    """Return readable text strings for each document at ``path``."""
    return [
        text
        for _, text in read_documents(
            path,
            use_ocr=use_ocr,
            allow_urls=allow_urls,
            max_url_bytes=max_url_bytes,
            timeout=timeout,
        )
    ]
