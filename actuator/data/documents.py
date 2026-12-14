"""Documents as text: PDF, Word, PowerPoint, Excel, HTML, Markdown, plain text, and safe URLs.

``actuator data generate --documents PATH`` turns a document, a folder of them, or an opted-in
HTTP(S) URL into text chunks for Q&A generation. When ``markitdown`` (the ``[documents]`` extra)
is installed it converts rich office and PDF formats to Markdown; clean stdlib fallbacks handle
plain text, Markdown, HTML, and OOXML office files (``.docx``, ``.pptx``, ``.xlsx``) even when
``markitdown`` is absent. Optional ``docling`` OCR and table extraction is enabled with
``use_ocr=True``.

URL intake is opt-in (``allow_urls=True``) and enforces strict SSRF protection: DNS resolution is
verified before every request and every redirect hop, refusing private, loopback, link-local,
metadata, and non-public IP ranges, with bounded response size and request timeout.
"""

from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import ssl
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from html.parser import HTMLParser
from pathlib import Path

from actuator.data.rows import DataRefusal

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
"""Supported document file extensions."""

MAX_URL_BYTES = 10 * 1024 * 1024
"""Default maximum downloaded size for URL intake (10 MiB)."""

URL_TIMEOUT_SECONDS = 30.0
"""Default per-request network timeout for URL intake (30 seconds)."""

MAX_URL_REDIRECTS = 5
"""Maximum number of HTTP redirects followed during URL intake."""

_MAX_OOXML_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
"""Safety ceiling on total uncompressed XML bytes read from an office archive."""

_FORBIDDEN_NETWORKS = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("ff00::/8"),
)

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
            return
        if self._skip_depth:
            return
        if lower == "br":
            self._parts.append("\n")
        elif lower in ("td", "th"):
            self._parts.append(" | ")
        elif lower in _BLOCK_HTML_TAGS:
            self._parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in _SKIP_HTML_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if lower in _BLOCK_HTML_TAGS:
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        joined = "\n".join(lines)
        return re.sub(r"\n{3,}", "\n\n", joined).strip()


def extract_html_text(html: str) -> str:
    """Extract readable plain text from an HTML string using only the Python standard library."""
    parser = _TextHTMLParser()
    parser.feed(html)
    parser.close()
    return parser.get_text()


def _is_url(value: str | Path) -> bool:
    if not isinstance(value, str):
        return False
    lower = value.strip().lower()
    return lower.startswith(("http://", "https://"))


def _is_forbidden_ip(address: str) -> bool:
    """Return True if ``address`` is private, loopback, link-local, metadata, or non-public."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return True
    return any(ip in net for net in _FORBIDDEN_NETWORKS)


def _resolve_url_safe(url: str) -> tuple[str, str, str, int, str, str]:
    """Validate ``url`` and resolve it to a pinned public IP address.

    Returns ``(normalized_url, pinned_ip, hostname, port, scheme, path_and_query)`` or raises
    :class:`DataRefusal` for non-HTTP(S) schemes, malformed ports, unresolvable hosts, or any
    private, loopback, link-local, metadata, group-routed, or non-public IP address.
    """
    cleaned = url.strip()
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise DataRefusal(
            f"{cleaned}: only http:// and https:// URLs are supported for document intake, "
            f"not {scheme or 'a missing scheme'}",
            code="refused",
        )
    hostname = parsed.hostname
    if not hostname:
        raise DataRefusal(f"{cleaned}: URL is missing a hostname", code="refused")
    try:
        explicit_port = parsed.port
    except ValueError:
        raise DataRefusal(f"{cleaned}: URL has an invalid port", code="refused") from None
    if explicit_port is not None and not (1 <= explicit_port <= 65535):
        raise DataRefusal(
            f"{cleaned}: URL port {explicit_port} is out of range (1-65535)",
            code="refused",
        )
    port = explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)
    path = parsed.path or "/"
    if not path.startswith("/"):
        path = "/" + path
    path_and_query = f"{path}?{parsed.query}" if parsed.query else path

    # Reject literal forbidden IP addresses immediately before DNS resolution.
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        if _is_forbidden_ip(hostname):
            raise DataRefusal(
                f"{cleaned}: refused URL targeting private, loopback, or link-local IP {hostname}",
                code="refused",
            )
        return cleaned, hostname, hostname, port, scheme, path_and_query

    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise DataRefusal(
            f"{cleaned}: could not resolve hostname {hostname!r}: {exc}",
            code="refused",
        ) from None
    if not infos:
        raise DataRefusal(
            f"{cleaned}: hostname {hostname!r} resolved to no IP addresses",
            code="refused",
        )
    pinned_ip: str | None = None
    for info in infos:
        sockaddr = info[4]
        addr = str(sockaddr[0])
        if _is_forbidden_ip(addr):
            raise DataRefusal(
                f"{cleaned}: refused URL because hostname {hostname!r} resolves to private, "
                f"loopback, or link-local address {addr}",
                code="refused",
            )
        if pinned_ip is None:
            pinned_ip = addr
    assert pinned_ip is not None
    return cleaned, pinned_ip, hostname, port, scheme, path_and_query


def validate_url_safe(url: str) -> str:
    """Validate that ``url`` is an HTTP(S) URL resolving strictly to public IP addresses.

    Refuses private, loopback, link-local, metadata, and non-public IP addresses to prevent SSRF.
    Returns the normalized URL string on success, or raises :class:`DataRefusal`.
    """
    normalized, *_ = _resolve_url_safe(url)
    return normalized


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP connection pinned directly to a validated IP address (bypasses DNS rebinding & proxies)."""

    def __init__(self, pinned_ip: str, port: int, *, timeout: float) -> None:
        super().__init__(host=pinned_ip, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection pinned directly to a validated IP with TLS SNI & hostname verification."""

    def __init__(
        self,
        pinned_ip: str,
        port: int,
        *,
        server_hostname: str,
        timeout: float,
        context: ssl.SSLContext | None = None,
    ) -> None:
        ctx = context if context is not None else ssl.create_default_context()
        super().__init__(host=pinned_ip, port=port, timeout=timeout, context=ctx)
        self._pinned_ip = pinned_ip
        self._server_hostname = server_hostname

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(
                raw_sock, server_hostname=self._server_hostname
            )
        except Exception:
            raw_sock.close()
            raise


def _format_host_header(hostname: str, scheme: str, port: int) -> str:
    host_part = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    default_port = 443 if scheme == "https" else 80
    return host_part if port == default_port else f"{host_part}:{port}"


def _suffix_from_content_type(content_type: str, url: str) -> str:
    lower_ct = content_type.split(";", 1)[0].strip().lower()
    mapping = {
        "text/html": ".html",
        "application/xhtml+xml": ".html",
        "text/plain": ".txt",
        "text/markdown": ".md",
        "application/pdf": ".pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    }
    if lower_ct in mapping:
        return mapping[lower_ct]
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
    """Fetch a public HTTP(S) URL with strict SSRF checks and extract its readable text.

    Requires explicit ``allow_urls=True`` opt-in. Re-validates DNS and IP safety on every
    redirect hop, enforces ``max_bytes`` while streaming, and enforces ``timeout``.
    """
    if not allow_urls:
        raise DataRefusal(
            f"{url}: URL document intake is disabled by default; pass allow_urls=True "
            f"(or --allow-urls) to fetch public HTTP(S) documents",
            code="refused",
        )
    if max_bytes < 1:
        raise DataRefusal("max_bytes must be a positive integer")

    current_url, pinned_ip, hostname, port, scheme, path_and_query = _resolve_url_safe(url)
    body = b""
    content_type = ""

    for hop in range(max_redirects + 1):
        host_header = _format_host_header(hostname, scheme, port)
        headers = {
            "Host": host_header,
            "User-Agent": "ActuatorDocumentIntake/1.0",
            "Connection": "close",
        }
        conn: http.client.HTTPConnection
        if scheme == "https":
            conn = _PinnedHTTPSConnection(
                pinned_ip,
                port,
                server_hostname=hostname,
                timeout=timeout,
            )
        else:
            conn = _PinnedHTTPConnection(pinned_ip, port, timeout=timeout)
        try:
            conn.request("GET", path_and_query, headers=headers)
            response = conn.getresponse()
            status = response.status
            if status in (301, 302, 303, 307, 308):
                location = response.getheader("Location")
                if not location:
                    raise DataRefusal(
                        f"{current_url}: HTTP {status} redirect without Location header"
                    )
                if hop >= max_redirects:
                    raise DataRefusal(
                        f"{url}: exceeded maximum redirect hops ({max_redirects})"
                    )
                next_url = urllib.parse.urljoin(current_url, location)
                current_url, pinned_ip, hostname, port, scheme, path_and_query = _resolve_url_safe(
                    next_url
                )
                continue
            if status < 200 or status >= 300:
                raise DataRefusal(
                    f"{current_url}: HTTP error {status}: {response.reason}"
                )
            content_type = str(response.getheader("Content-Type") or "")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = response.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise DataRefusal(
                        f"{current_url}: response exceeded the {max_bytes}-byte size limit"
                    )
                chunks.append(chunk)
            body = b"".join(chunks)
            break
        except DataRefusal:
            raise
        except (http.client.HTTPException, ssl.SSLError, OSError) as exc:
            raise DataRefusal(f"{current_url}: network error: {exc}") from None
        finally:
            conn.close()

    suffix = _suffix_from_content_type(content_type, current_url)
    if suffix in (".html", ".htm"):
        decoded = body.decode("utf-8", errors="replace")
        text = extract_html_text(decoded)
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


def _extract_docx_stdlib(path: Path) -> str:
    budget = [0]
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if "word/document.xml" not in zf.namelist():
                raise DataRefusal(f"{path}: not a valid DOCX archive (missing word/document.xml)")
            xml_bytes = _safe_zip_read(zf, "word/document.xml", budget)
    except (zipfile.BadZipFile, OSError, KeyError) as exc:
        raise DataRefusal(f"{path}: could not be read as a Word document: {exc}") from None
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise DataRefusal(f"{path}: malformed XML in Word document: {exc}") from None
    paragraphs: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p") or elem.tag == "p":
            runs = [
                node.text
                for node in elem.iter()
                if (node.tag.endswith("}t") or node.tag == "t") and node.text
            ]
            line = "".join(runs).strip()
            if line:
                paragraphs.append(line)
    return "\n\n".join(paragraphs)


def _extract_pptx_stdlib(path: Path) -> str:
    budget = [0]
    try:
        with zipfile.ZipFile(path, "r") as zf:
            slides = sorted(
                (
                    name
                    for name in zf.namelist()
                    if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
                ),
                key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)),  # type: ignore[union-attr]
            )
            if not slides:
                raise DataRefusal(f"{path}: not a valid PPTX archive (no slides found)")
            slide_blocks: list[str] = []
            for idx, slide_name in enumerate(slides, start=1):
                xml_bytes = _safe_zip_read(zf, slide_name, budget)
                root = ET.fromstring(xml_bytes)
                lines: list[str] = []
                for elem in root.iter():
                    if elem.tag.endswith("}p") or elem.tag == "p":
                        runs = [
                            node.text
                            for node in elem.iter()
                            if (node.tag.endswith("}t") or node.tag == "t") and node.text
                        ]
                        text = "".join(runs).strip()
                        if text:
                            lines.append(text)
                if lines:
                    slide_blocks.append(f"## Slide {idx}\n" + "\n".join(lines))
    except DataRefusal:
        raise
    except (zipfile.BadZipFile, ET.ParseError, OSError, KeyError) as exc:
        raise DataRefusal(f"{path}: could not be read as a PowerPoint file: {exc}") from None
    return "\n\n".join(slide_blocks)


def _extract_xlsx_stdlib(path: Path) -> str:
    budget = [0]
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in names:
                ss_root = ET.fromstring(_safe_zip_read(zf, "xl/sharedStrings.xml", budget))
                for si in ss_root:
                    if si.tag.endswith("}si") or si.tag == "si":
                        pieces = [
                            node.text
                            for node in si.iter()
                            if (node.tag.endswith("}t") or node.tag == "t") and node.text
                        ]
                        shared_strings.append("".join(pieces))
            sheets = sorted(
                (
                    name
                    for name in names
                    if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)
                ),
                key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)),  # type: ignore[union-attr]
            )
            if not sheets:
                raise DataRefusal(f"{path}: not a valid XLSX archive (no worksheets found)")
            sheet_blocks: list[str] = []
            for idx, sheet_name in enumerate(sheets, start=1):
                root = ET.fromstring(_safe_zip_read(zf, sheet_name, budget))
                row_lines: list[str] = []
                for row_el in root.iter():
                    if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                        continue
                    cells: list[str] = []
                    for cell in row_el:
                        if not (cell.tag.endswith("}c") or cell.tag == "c"):
                            continue
                        cell_type = cell.attrib.get("t", "")
                        val = ""
                        if cell_type == "inlineStr":
                            parts = [
                                node.text
                                for node in cell.iter()
                                if (node.tag.endswith("}t") or node.tag == "t") and node.text
                            ]
                            val = "".join(parts)
                        else:
                            v_node = next(
                                (
                                    node
                                    for node in cell
                                    if node.tag.endswith("}v") or node.tag == "v"
                                ),
                                None,
                            )
                            if v_node is not None and v_node.text is not None:
                                raw_v = v_node.text
                                if cell_type == "s":
                                    try:
                                        val = shared_strings[int(raw_v)]
                                    except (ValueError, IndexError):
                                        val = raw_v
                                else:
                                    val = raw_v
                        cells.append(val.strip())
                    if any(cells):
                        row_lines.append(" | ".join(cells))
                if row_lines:
                    sheet_blocks.append(f"## Sheet {idx}\n" + "\n".join(row_lines))
    except DataRefusal:
        raise
    except (zipfile.BadZipFile, ET.ParseError, OSError, KeyError) as exc:
        raise DataRefusal(f"{path}: could not be read as an Excel workbook: {exc}") from None
    return "\n\n".join(sheet_blocks)


def _read_with_docling(file: Path) -> str:
    """Convert ``file`` using optional ``docling`` with OCR and table extraction enabled."""
    try:
        from docling.document_converter import DocumentConverter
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
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import PdfPipelineOptions
                from docling.document_converter import PdfFormatOption

                opts = PdfPipelineOptions()
                if hasattr(opts, "do_ocr"):
                    opts.do_ocr = True
                if hasattr(opts, "do_table_structure"):
                    opts.do_table_structure = True
                converter = DocumentConverter(
                    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
                )
            except Exception:  # noqa: BLE001 - fall back to default DocumentConverter options
                converter = DocumentConverter()
        if converter is None:
            converter = DocumentConverter()
        result = converter.convert(str(file))
        doc = getattr(result, "document", result)
        return str(doc.export_to_markdown())
    except DataRefusal:
        raise
    except Exception as exc:  # noqa: BLE001
        reason = " ".join(str(exc).split())
        raise DataRefusal(f"{file}: docling OCR conversion failed: {reason}") from None


def _read_file_text(file: Path, *, use_ocr: bool = False) -> str:
    """Read a single local document file to plain text or Markdown."""
    suffix = file.suffix.lower()
    if use_ocr and suffix in (".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm"):
        return _read_with_docling(file)

    # Prefer markitdown when installed for consistent Markdown conversion.
    try:
        from markitdown import MarkItDown, MarkItDownException
    except ImportError:
        MarkItDown = None  # type: ignore[assignment]
        MarkItDownException = OSError  # type: ignore[assignment]

    if MarkItDown is not None:
        try:
            text = MarkItDown().convert(file).markdown
            if text and text.strip():
                return text.strip()
        except (MarkItDownException, OSError) as exc:
            if suffix not in (".md", ".markdown", ".txt", ".html", ".htm", ".docx", ".pptx", ".xlsx"):
                reason = " ".join(str(exc).split())
                raise DataRefusal(f"{file}: could not be read as a document: {reason}") from None

    # Clean stdlib fallbacks when markitdown is absent or returned empty text.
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
        remedies=(
            {"addon": "documents"},
            {"command": install_command("documents")},
        ),
    )


def read_documents(
    source: str | Path | Sequence[str | Path],
    *,
    use_ocr: bool = False,
    allow_urls: bool = False,
    max_url_bytes: int = MAX_URL_BYTES,
    timeout: float = URL_TIMEOUT_SECONDS,
) -> list[tuple[str, str]]:
    """Read one document, a folder of documents, a URL, or a sequence of them.

    Returns a list of ``(source_name, text)`` tuples in deterministic order, skipping empty
    documents. Refuses with :class:`DataRefusal` when no text can be read.
    """
    items: Sequence[str | Path] = (
        [source] if isinstance(source, (str, Path)) else list(source)
    )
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
                    f"documents in this folder, or name one file"
                )
        elif path.is_file():
            if path.suffix.lower() not in SUFFIXES:
                raise DataRefusal(
                    f"{path}: reads {', '.join(SUFFIXES)} documents, "
                    f"not {path.suffix or 'a file with no extension'}"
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
    """The text of each document at ``path``: a file, a folder of files, a public URL (with
    ``allow_urls=True``), or a sequence of them, in name order; documents with no text are left
    out. Refused where nothing can be read."""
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
