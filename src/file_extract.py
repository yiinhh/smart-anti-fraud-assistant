"""Local text extraction for images, PDF, Word, Excel and plain-text files.

All parsing happens on this machine. OCR is provided by RapidOCR (ONNX), which
runs locally; no uploaded bytes are sent to a remote service.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import hashlib
from typing import Any

import numpy as np
from PIL import Image, ImageOps

MAX_FILE_BYTES = 20 * 1024 * 1024
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".log", ".tsv"}
DOCX_EXTENSIONS = {".docx"}
XLSX_EXTENSIONS = {".xlsx"}
SUPPORTED_EXTENSIONS = tuple(
    sorted(IMAGE_EXTENSIONS | TEXT_EXTENSIONS | DOCX_EXTENSIONS | XLSX_EXTENSIONS | {".pdf"})
)
SUPPORTED_LABEL = "图片、PDF、Word(.docx)、Excel(.xlsx)、TXT/MD/CSV/JSON/LOG"


class FileExtractionError(ValueError):
    """User-facing extraction failure."""


@dataclass
class ExtractedDocument:
    text: str
    method: str
    warnings: list[str] = field(default_factory=list)
    pages: int | None = None
    images_ocr: int = 0
    ocr_confidence: float | None = None


@lru_cache(maxsize=1)
def _ocr_engine():
    """Load the local OCR engine once; return a clear error when unavailable."""
    try:
        from rapidocr import RapidOCR  # type: ignore
    except ImportError as first_error:  # pragma: no cover - dependency path
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
        except ImportError:
            raise FileExtractionError(
                "图片/PDF OCR 组件未安装。请运行 `pip install -r requirements.txt`，"
                "并确认已安装 rapidocr 及其 ONNX Runtime 依赖。"
            ) from first_error
    try:
        return RapidOCR()
    except Exception as exc:  # pragma: no cover - environment-specific model load
        raise FileExtractionError(f"OCR 组件初始化失败：{exc}") from exc


def _normalise_ocr_output(output: Any) -> list[tuple[str, float]]:
    """Accept the current RapidOCR output object and the legacy tuple API."""
    if output is None:
        return []
    if hasattr(output, "txts"):
        texts = getattr(output, "txts", None) or []
        scores = getattr(output, "scores", None) or []
        return [
            (str(text), float(score) if score is not None else 0.0)
            for text, score in zip(texts, scores)
            if str(text).strip()
        ]
    if isinstance(output, tuple):
        # Legacy rapidocr_onnxruntime returns (result, elapsed); some releases
        # return a wrapped result. Keep only the first list-like component.
        output = output[0] if output else []
    if isinstance(output, list):
        result: list[tuple[str, float]] = []
        for row in output:
            if isinstance(row, (list, tuple)) and len(row) >= 3:
                text = str(row[1]).strip()
                if text:
                    try:
                        score = float(row[2])
                    except (TypeError, ValueError):
                        score = 0.0
                    result.append((text, score))
        return result
    return []


def _prepare_image(image: Image.Image) -> Image.Image:
    try:
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:
        raise FileExtractionError(f"图片无法读取：{exc}") from exc
    max_side = 3000
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


def _ocr_image(image: Image.Image) -> tuple[str, list[float]]:
    engine = _ocr_engine()
    image = _prepare_image(image)
    try:
        output = engine(np.asarray(image))
    except Exception as exc:
        raise FileExtractionError(f"图片 OCR 失败：{exc}") from exc
    lines = _normalise_ocr_output(output)
    text = "\n".join(line for line, _ in lines)
    return text, [score for _, score in lines]


def _merge_ocr_confidence(scores: list[float]) -> float | None:
    if not scores:
        return None
    return float(sum(scores) / len(scores))


def _decode_text(data: bytes) -> str:
    if b"\x00" in data:
        raise FileExtractionError("该文件看起来不是纯文本文件。")
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "big5", "utf-16"):
        try:
            text = data.decode(encoding)
        except (UnicodeDecodeError, UnicodeError):
            continue
        if text.count("\ufffd") <= max(3, len(text) * 0.001):
            return text
    raise FileExtractionError("无法识别文本编码，请将文件另存为 UTF-8 文本后重试。")


def _looks_like_image(data: bytes) -> bool:
    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
        return True
    except Exception:
        return False


def _extract_image(data: bytes, name: str) -> ExtractedDocument:
    try:
        with Image.open(BytesIO(data)) as image:
            text, scores = _ocr_image(image)
    except FileExtractionError:
        raise
    except Exception as exc:
        raise FileExtractionError(f"无法读取图片 {name}：{exc}") from exc
    if not text.strip():
        raise FileExtractionError(
            "图片中未识别出可读文字。请上传更清晰、文字更大的截图，或裁剪出文字区域后重试。"
        )
    return ExtractedDocument(
        text=text,
        method="图片 OCR（RapidOCR 本地识别）",
        warnings=["图片 OCR 可能存在误识别，请对照原图核对文字。"],
        images_ocr=1,
        ocr_confidence=_merge_ocr_confidence(scores),
    )


def _extract_text(data: bytes) -> ExtractedDocument:
    text = _decode_text(data)
    if not text.strip():
        raise FileExtractionError("文件中没有可提取的文字。")
    return ExtractedDocument(text=text, method="文本读取")


def _pdf_page_text(page) -> str:
    try:
        return page.extract_text() or ""
    except Exception:
        return ""


def _render_pdf_page(document, index: int) -> Image.Image:
    page = document[index]
    try:
        bitmap = page.render(scale=2.0)
        image = bitmap.to_pil().convert("RGB")
        return image
    finally:
        try:
            page.close()
        except Exception:
            pass


def _extract_pdf(data: bytes) -> ExtractedDocument:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency path
        raise FileExtractionError("缺少 PDF 解析组件 pypdf，请安装 requirements.txt。") from exc
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise FileExtractionError("这个 PDF 已加密，无法读取文字。") from exc
        page_count = len(reader.pages)
        page_texts: list[str] = []
        ocr_pages: list[int] = []
        all_scores: list[float] = []
        pdfium_document = None
        pdfium_failed = False
        unread_scan_pages = 0
        for index, page in enumerate(reader.pages):
            text = _pdf_page_text(page).strip()
            meaningful = sum(char.isalnum() for char in text)
            if meaningful < 8:
                if pdfium_document is None and not pdfium_failed:
                    try:
                        import pypdfium2 as pdfium  # type: ignore
                        pdfium_document = pdfium.PdfDocument(data)
                    except Exception:
                        pdfium_failed = True
                if pdfium_document is not None:
                    try:
                        image = _render_pdf_page(pdfium_document, index)
                        ocr_text, scores = _ocr_image(image)
                        if ocr_text.strip():
                            page_texts.append(ocr_text)
                            ocr_pages.append(index + 1)
                            all_scores.extend(scores)
                        else:
                            page_texts.append(text)
                    except Exception:
                        pdfium_failed = True
                        unread_scan_pages += 1
                        page_texts.append(text)
                else:
                    unread_scan_pages += 1
                    page_texts.append(text)
            else:
                page_texts.append(text)
        if pdfium_document is not None:
            try:
                pdfium_document.close()
            except Exception:
                pass
        final_text = "\n\n".join(part for part in page_texts if part.strip())
        if not final_text.strip():
            raise FileExtractionError(
                "PDF 中没有提取到文字；如果它是扫描件，请确认 OCR 依赖可用或上传页面截图。"
            )
        warnings: list[str] = []
        if ocr_pages:
            warnings.append(
                "PDF 的以下页面没有可用文字层，已用 OCR 识别："
                + "、".join(str(page) for page in ocr_pages)
                + "。OCR 可能存在误识别，请核对原件。"
            )
        if unread_scan_pages:
            warnings.append(
                f"有 {unread_scan_pages} 页没有可用文字层且未能 OCR，提取结果可能不完整。"
            )
        return ExtractedDocument(
            text=final_text,
            method="PDF 文字层" + (" + OCR" if ocr_pages else ""),
            warnings=warnings,
            pages=page_count,
            images_ocr=len(ocr_pages),
            ocr_confidence=_merge_ocr_confidence(all_scores),
        )
    except FileExtractionError:
        raise
    except Exception as exc:
        raise FileExtractionError(f"PDF 解析失败：{exc}") from exc


def _docx_paragraph_text(paragraph) -> str:
    return str(getattr(paragraph, "text", "") or "").strip()


def _extract_docx(data: bytes) -> ExtractedDocument:
    try:
        from docx import Document
        from docx.opc.constants import RELATIONSHIP_TYPE as RT
    except ImportError as exc:  # pragma: no cover - dependency path
        raise FileExtractionError("缺少 Word 解析组件 python-docx，请安装 requirements.txt。") from exc
    try:
        document = Document(BytesIO(data))
    except Exception as exc:
        raise FileExtractionError(f"Word 文档解析失败：{exc}") from exc

    parts: list[str] = []
    seen_blocks: set[str] = set()
    for paragraph in document.paragraphs:
        text = _docx_paragraph_text(paragraph)
        if text and text not in seen_blocks:
            parts.append(text)
            seen_blocks.add(text)
    for table in document.tables:
        rows: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                row_text = " | ".join(cells)
                if row_text not in seen_blocks:
                    rows.append(row_text)
                    seen_blocks.add(row_text)
        if rows:
            parts.extend(rows)
    for section in document.sections:
        for header in (section.header, section.footer):
            for paragraph in header.paragraphs:
                text = _docx_paragraph_text(paragraph)
                if text and text not in seen_blocks:
                    parts.append(text)
                    seen_blocks.add(text)

    image_parts = []
    for relationship in document.part.rels.values():
        if getattr(relationship, "reltype", "") == RT.IMAGE:
            target = relationship.target_part
            blob = getattr(target, "blob", None)
            if blob:
                image_parts.append(blob)

    warnings: list[str] = []
    image_texts: list[str] = []
    scores: list[float] = []
    seen_images: set[bytes] = set()
    for blob in image_parts:
        digest = hashlib.sha256(blob).digest()
        if digest in seen_images:
            continue
        seen_images.add(digest)
        try:
            with Image.open(BytesIO(blob)) as image:
                text, image_scores = _ocr_image(image)
            if text.strip():
                image_texts.append(text)
                scores.extend(image_scores)
        except Exception:
            warnings.append("文档中有一张内嵌图片未能 OCR，可能遗漏图片中的文字。")
    if image_texts:
        parts.append("【文档内嵌图片文字】\n" + "\n\n".join(image_texts))
        warnings.append("已对 Word 内嵌图片进行 OCR；其文字不保证与版面顺序一致。")

    final_text = "\n".join(part for part in parts if part and part.strip())
    if not final_text.strip():
        raise FileExtractionError("Word 文档中没有提取到文字。")
    return ExtractedDocument(
        text=final_text,
        method="Word 文档阅读" + (" + 内嵌图片 OCR" if image_texts else ""),
        warnings=warnings,
        images_ocr=len(image_texts),
        ocr_confidence=_merge_ocr_confidence(scores),
    )


def _extract_xlsx(data: bytes) -> ExtractedDocument:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:  # pragma: no cover - dependency path
        raise FileExtractionError("缺少 Excel 解析组件 openpyxl，请安装 requirements.txt。") from exc
    try:
        workbook = load_workbook(BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise FileExtractionError(f"Excel 文件解析失败：{exc}") from exc
    lines: list[str] = []
    try:
        for sheet in workbook.worksheets:
            lines.append(f"【工作表：{sheet.title}】")
            for row in sheet.iter_rows(values_only=True):
                values = [str(cell).strip() for cell in row if cell is not None and str(cell).strip()]
                if values:
                    lines.append(" | ".join(values))
    finally:
        try:
            workbook.close()
        except Exception:
            pass
    text = "\n".join(lines).strip()
    if not text:
        raise FileExtractionError("Excel 文件中没有提取到文字。")
    return ExtractedDocument(
        text=text,
        method="Excel 表格读取",
        warnings=["仅提取 Excel 工作表中保存的单元格值；不解析图片或图表中的文字。"],
    )


def extract_file(filename: str, data: bytes) -> ExtractedDocument:
    """Extract all locally available text from an uploaded file."""
    if not filename:
        filename = "uploaded.bin"
    name = Path(filename).name
    suffix = Path(name).suffix.lower()
    if len(data) > MAX_FILE_BYTES:
        raise FileExtractionError(
            f"文件过大（上限 {MAX_FILE_BYTES // 1024 // 1024} MB），请压缩或拆分后再试。"
        )
    if not data:
        raise FileExtractionError("上传的文件为空。")

    try:
        if suffix in IMAGE_EXTENSIONS or _looks_like_image(data):
            return _extract_image(data, name)
        if suffix == ".pdf" or data.startswith(b"%PDF-"):
            return _extract_pdf(data)
        if suffix in DOCX_EXTENSIONS:
            return _extract_docx(data)
        if suffix in XLSX_EXTENSIONS:
            return _extract_xlsx(data)
        if suffix in TEXT_EXTENSIONS:
            return _extract_text(data)
        if suffix == ".doc":
            raise FileExtractionError("暂不支持旧版 .doc。请在 Word 中另存为 .docx 后再上传。")
        # Friendly fallback for files whose extension is unknown but which are
        # actually UTF-8/GBK text (e.g. a pasted .json or .eml body).
        try:
            return _extract_text(data)
        except FileExtractionError:
            raise FileExtractionError(
                "暂不支持该文件格式。目前支持：" + SUPPORTED_LABEL + "。"
            )
    except FileExtractionError:
        raise
    except Exception as exc:
        raise FileExtractionError(f"文件解析失败：{exc}") from exc
