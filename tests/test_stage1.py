import io
import time

import fitz
import pytest
from PIL import Image

import app as app_module


@pytest.fixture
def client(monkeypatch):
    app_module.JOBS.clear()
    app = app_module.create_app({"TESTING": True})
    return app.test_client()


def pdf_bytes(*texts):
    doc = fitz.open()
    for text in texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    result = doc.tobytes()
    doc.close()
    return result


def wait_result(client, response, timeout=3):
    job_id = response.location.rsplit("/", 1)[-1]
    end = time.time() + timeout
    while time.time() < end:
        job = app_module.JOBS[job_id]
        if job["status"] in {"complete", "error"}:
            return client.get(f"/result/{job_id}")
        time.sleep(0.01)
    raise AssertionError("extraction did not finish")


def test_home_renders_upload_rules(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"20 MB" in response.data and b"100 pages" in response.data


def test_home_has_stylesheet_and_visible_upload_form(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b'<form action="/upload" method="post"' in response.data
    assert b'name="document"' in response.data
    assert b'name="document_type"' in response.data
    assert b'Gold loan agreement' in response.data
    assert b'Personal loan agreement' in response.data
    assert b'Job offer letter' in response.data
    assert b'type="submit"' in response.data
    css_response = client.get("/static/style.css")
    assert css_response.status_code == 200
    css = css_response.get_data(as_text=True)
    assert css.strip(), "static/style.css must not be empty"
    assert ".upload form" in css and ".button.primary" in css


def test_real_tesseract_ocr_on_synthetic_scan():
    from extraction import _ocr
    image = Image.new("RGB", (1400, 280), "white")
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(image)
    draw.text((35, 55), "SYNTHETIC GOLD LOAN AGREEMENT", fill="black", font=ImageFont.truetype("arial.ttf", 46))
    draw.text((35, 145), "Principal amount: 50000 rupees", fill="black", font=ImageFont.truetype("arial.ttf", 42))
    text, confidence = _ocr(image)
    normalized = " ".join(text.upper().split())
    assert "SYNTHETIC GOLD LOAN AGREEMENT" in normalized
    assert "PRINCIPAL AMOUNT: 50000 RUPEES" in normalized
    assert confidence is not None and confidence >= 60


def test_extracts_text_from_every_pdf_page(client):
    response = client.post("/upload", data={"document_type": "gold_loan", "document": (io.BytesIO(pdf_bytes("GOLD LOAN AGREEMENT. First page agreement text.", "Second page agreement text.")), "loan.pdf")}, content_type="multipart/form-data")
    assert response.status_code == 302
    result = wait_result(client, response)
    assert result.status_code == 200
    assert b"Page 1" in result.data and b"Page 2" in result.data
    assert b"First page agreement text." in result.data and b"Second page agreement text." in result.data


def test_scanned_pdf_uses_ocr_and_marks_low_confidence(client, monkeypatch):
    def fake_ocr(_image):
        return "OCR output sample", 42.0
    monkeypatch.setattr("extraction._ocr", fake_ocr)
    response = client.post("/upload", data={"document_type": "gold_loan", "document": (io.BytesIO(pdf_bytes("")), "scan.pdf")}, content_type="multipart/form-data")
    result = wait_result(client, response)
    assert b"OCR output sample" in result.data
    assert b"low confidence" in result.data


def test_rejects_unsupported_extension(client):
    response = client.post("/upload", data={"document_type": "gold_loan", "document": (io.BytesIO(b"not a document"), "notes.txt")}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert b"not supported" in response.data


def test_rejects_invalid_pdf(client):
    response = client.post("/upload", data={"document_type": "gold_loan", "document": (io.BytesIO(b"not a pdf"), "broken.pdf")}, content_type="multipart/form-data")
    assert response.status_code == 400


def test_rejects_pdf_over_page_limit(client):
    doc = fitz.open()
    for _ in range(101):
        doc.new_page()
    data = doc.tobytes()
    doc.close()
    response = client.post("/upload", data={"document_type": "gold_loan", "document": (io.BytesIO(data), "too-many-pages.pdf")}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert b"1 to 100 pages" in response.data


def test_rejects_upload_over_size_limit(client):
    response = client.post("/upload", data={"document_type": "gold_loan", "document": (io.BytesIO(b"a" * (app_module.MAX_UPLOAD_BYTES + 1)), "big.pdf")}, content_type="multipart/form-data")
    assert response.status_code == 413


def test_reads_png_upload(client, monkeypatch):
    output = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(output, format="PNG")
    monkeypatch.setattr("extraction._ocr", lambda _image: ("Image page text", 88.0))
    response = client.post("/upload", data={"document_type": "gold_loan", "document": (io.BytesIO(output.getvalue()), "page.png")}, content_type="multipart/form-data")
    result = wait_result(client, response)
    assert b"Image page text" in result.data
    assert b"No numbered clauses were found" in result.data


def test_upload_requires_explicit_document_type(client):
    response = client.post("/upload", data={"document": (io.BytesIO(pdf_bytes("1. Term. A term.")), "unknown.pdf")}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert b"Choose a document type" in response.data


@pytest.mark.parametrize(("type_key", "expected"), [
    ("gold_loan", "Gold loan agreement"),
    ("personal_loan", "Personal loan agreement"),
    ("job_offer", "Job offer letter"),
])
def test_upload_keeps_the_user_selected_type(client, monkeypatch, type_key, expected):
    captured = {}

    def fake_analysis(pages, progress=None, **kwargs):
        captured["type"] = kwargs["agreement_type"]
        return {"document_type": kwargs["agreement_type"], "model": "test", "num_ctx": 8192,
                "total_clauses": 1, "findings": [], "risk": {"score": 0, "overall_level": "Low",
                "counts": {"High": 0, "Medium": 0, "Low": 1}, "conflicts": 0, "complete": True,
                "analyzed_clauses": 1, "total_clauses": 1, "formula": "0"},
                "timings": {"split_seconds": 0, "checklist_seconds": 0, "merge_seconds": 0, "total_seconds": 0, "model_batches": []},
                "analyzed_clause_ids": ["p1-c1"]}

    monkeypatch.setattr(app_module, "analyze_agreement", fake_analysis)
    response = client.post("/upload", data={"document_type": type_key,
        "document": (io.BytesIO(pdf_bytes("1. Term. A stated made-up term.")), "choice.pdf")}, content_type="multipart/form-data")
    result = wait_result(client, response)
    assert result.status_code == 200
    assert captured["type"] == expected
    assert expected.encode() in result.data
