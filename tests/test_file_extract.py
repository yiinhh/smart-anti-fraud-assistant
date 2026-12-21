"""File parsing tests use only synthetic, non-sensitive files."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from PIL import Image

from src.file_extract import (
    FileExtractionError,
    extract_file,
)

ROOT = Path(__file__).resolve().parents[1]
IMAGE_FIXTURE = ROOT / "examples" / "fake_sms_screenshot.png"


def test_text_extraction_and_encoding(tmp_path):
    path = tmp_path / "message.txt"
    path.write_bytes("请把验证码告诉我。".encode("gb18030"))
    document = extract_file(path.name, path.read_bytes())
    assert "验证码" in document.text
    assert document.method == "文本读取"


def test_empty_and_binary_files_are_rejected():
    with pytest.raises(FileExtractionError):
        extract_file("empty.txt", b"")
    with pytest.raises(FileExtractionError):
        extract_file("binary.bin", b"\x00\x01\x02")


def test_pdf_text_layer(tmp_path):
    path = tmp_path / "text.pdf"
    fig = plt.figure(figsize=(6, 2))
    fig.text(0.1, 0.55, "Hello PDF extraction test", fontsize=18)
    fig.savefig(path)
    plt.close(fig)
    document = extract_file(path.name, path.read_bytes())
    assert document.method == "PDF 文字层"
    assert "Hello PDF extraction test" in document.text
    assert document.pages == 1


def test_scanned_pdf_uses_ocr_fallback(monkeypatch, tmp_path):
    path = tmp_path / "scanned.pdf"
    Image.open(IMAGE_FIXTURE).save(path, "PDF")
    monkeypatch.setattr(
        "src.file_extract._ocr_image",
        lambda image: ("扫描页中的验证码", [0.9]),
    )
    document = extract_file(path.name, path.read_bytes())
    assert "OCR" in document.method
    assert "扫描页中的验证码" in document.text
    assert "1" in " ".join(document.warnings)


@pytest.mark.skipif(not IMAGE_FIXTURE.is_file(), reason="demo screenshot missing")
def test_image_ocr_fixture():
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")
    document = extract_file(IMAGE_FIXTURE.name, IMAGE_FIXTURE.read_bytes())
    assert "OCR" in document.method
    assert "验证码" in document.text
    assert document.ocr_confidence is not None and 0 <= document.ocr_confidence <= 1


def test_docx_text_tables_and_embedded_image_ocr(monkeypatch, tmp_path):
    from docx import Document

    path = tmp_path / "message.docx"
    document = Document()
    document.add_paragraph("请把验证码告诉我。")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "安全账户"
    table.cell(0, 1).text = "转账"
    document.add_picture(str(IMAGE_FIXTURE))
    document.save(path)
    monkeypatch.setattr(
        "src.file_extract._ocr_image",
        lambda image: ("内嵌图片文字", [0.8]),
    )
    extracted = extract_file(path.name, path.read_bytes())
    assert "验证码" in extracted.text
    assert "安全账户 | 转账" in extracted.text
    assert "内嵌图片文字" in extracted.text


def test_xlsx_cells(tmp_path):
    from openpyxl import Workbook

    path = tmp_path / "message.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "消息"
    sheet.append(["发件人", "内容"])
    sheet.append(["客服", "请提供验证码"])
    workbook.save(path)
    extracted = extract_file(path.name, path.read_bytes())
    assert "【工作表：消息】" in extracted.text
    assert "请提供验证码" in extracted.text
