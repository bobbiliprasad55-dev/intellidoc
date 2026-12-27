from __future__ import annotations

import io
import os
import threading
import uuid
from pathlib import Path

import fitz
from flask import Flask, jsonify, redirect, render_template, request, url_for
from PIL import Image
from werkzeug.utils import secure_filename

from clause_analysis import AnalysisError, analyze_agreement, split_clauses
from extraction import extract_document

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_PAGES = 100
ALLOWED_EXTENSIONS = {"pdf", "jpg", "jpeg", "png"}
DOCUMENT_TYPES = {"gold_loan": "Gold loan agreement", "personal_loan": "Personal loan agreement", "job_offer": "Job offer letter"}
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(SECRET_KEY=os.environ.get("INTELLIDOC_SECRET", "local-dev-only"), MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES)
    if test_config:
        app.config.update(test_config)

    @app.get("/")
    def home():
        return render_template("index.html", max_mb=MAX_UPLOAD_BYTES // (1024 * 1024), max_pages=MAX_PAGES, document_types=DOCUMENT_TYPES)

    @app.post("/upload")
    def upload():
        type_key = request.form.get("document_type", "")
        selected_type = DOCUMENT_TYPES.get(type_key)
        if not selected_type:
            return render_template("index.html", error="Choose a document type before uploading.", max_mb=MAX_UPLOAD_BYTES // (1024 * 1024), max_pages=MAX_PAGES, document_types=DOCUMENT_TYPES), 400
        file = request.files.get("document")
        if not file or not file.filename:
            return render_template("index.html", error="Choose a PDF, JPG, or PNG file.", max_mb=MAX_UPLOAD_BYTES // (1024 * 1024), max_pages=MAX_PAGES, document_types=DOCUMENT_TYPES), 400
        display_name = secure_filename(Path(file.filename).name)
        suffix = Path(display_name).suffix.lower().lstrip(".")
        if suffix not in ALLOWED_EXTENSIONS:
            return render_template("index.html", error="That file type is not supported.", max_mb=MAX_UPLOAD_BYTES // (1024 * 1024), max_pages=MAX_PAGES, document_types=DOCUMENT_TYPES), 400
        data = file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            return render_template("index.html", error="The file is larger than 20 MB.", max_mb=MAX_UPLOAD_BYTES // (1024 * 1024), max_pages=MAX_PAGES, document_types=DOCUMENT_TYPES), 413
        try:
            if suffix == "pdf":
                with fitz.open(stream=data, filetype="pdf") as pdf:
                    if pdf.needs_pass:
                        raise ValueError("Password-protected PDFs are not supported.")
                    if len(pdf) < 1 or len(pdf) > MAX_PAGES:
                        raise ValueError(f"PDFs must contain 1 to {MAX_PAGES} pages.")
            else:
                with Image.open(io.BytesIO(data)) as image:
                    image.verify()
        except (fitz.FileDataError, fitz.EmptyFileError, OSError, ValueError) as exc:
            message = str(exc) if isinstance(exc, ValueError) and str(exc) else "The file could not be read as a valid document."
            return render_template("index.html", error=message, max_mb=MAX_UPLOAD_BYTES // (1024 * 1024), max_pages=MAX_PAGES, document_types=DOCUMENT_TYPES), 400

        job_id = uuid.uuid4().hex
        job = {
            "id": job_id, "name": display_name, "document_type": selected_type, "status": "queued", "phase": "queued",
            "pages_done": 0, "pages_total": 0, "clauses_done": 0, "clauses_total": 0,
            "detail": "Waiting to read the document", "pages": [], "clauses": [], "analysis": None,
            "live_findings": [], "error": None,
        }
        with JOBS_LOCK:
            JOBS[job_id] = job

        def report(done: int, total: int, status: str = "processing") -> None:
            with JOBS_LOCK:
                job.update(status=status, phase="extracting", pages_done=done, pages_total=total,
                           detail=f"Reading page {min(done + 1, total)} of {total}" if total else "Preparing page count")

        def worker() -> None:
            try:
                pages = extract_document(data, suffix, progress=report)
                with JOBS_LOCK:
                    job.update(phase="splitting", pages=pages, pages_done=len(pages), pages_total=len(pages),
                               detail="Splitting numbered clauses", status="processing")
                clauses = split_clauses(pages)
                with JOBS_LOCK:
                    job.update(clauses=clauses, clauses_total=len(clauses))

                def analysis_progress(update: dict) -> None:
                    with JOBS_LOCK:
                        job.update(status="processing", **update)

                analysis_progress({"phase": "classifying", "clauses_done": 0, "clauses_total": len(clauses),
                                   "detail": "Identifying agreement type"})
                analysis = analyze_agreement(pages, progress=analysis_progress, agreement_type=selected_type)
                with JOBS_LOCK:
                    job.update(pages=pages, clauses=clauses, analysis=analysis,
                               clauses_done=len(clauses), clauses_total=len(clauses),
                               phase="complete", detail="Analysis complete", status="complete")
            except AnalysisError as exc:
                with JOBS_LOCK:
                    job.update(status="error", phase="error", error=str(exc), detail="Analysis stopped")
            except Exception:
                # Do not include document text or raw exception details in logs or the UI.
                with JOBS_LOCK:
                    job.update(status="error", phase="error", error="Document processing failed. Check that the file is valid and required local tools are running.", detail="Processing stopped")

        threading.Thread(target=worker, daemon=True).start()
        return redirect(url_for("processing", job_id=job_id))

    @app.get("/processing/<job_id>")
    def processing(job_id: str):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if not job:
                return "Analysis not found or expired.", 404
            snapshot = dict(job)
        return render_template("processing.html", job=snapshot)

    @app.get("/api/progress/<job_id>")
    def progress(job_id: str):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if not job:
                return jsonify(error="Analysis not found or expired."), 404
            return jsonify({key: job[key] for key in (
                "id", "name", "status", "phase", "pages_done", "pages_total",
                "clauses_done", "clauses_total", "detail", "live_findings", "error",
            )})

    @app.get("/result/<job_id>")
    def result(job_id: str):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if not job:
                return "Analysis not found or expired.", 404
            snapshot = dict(job)
        if snapshot["status"] not in {"complete", "error"}:
            return redirect(url_for("processing", job_id=job_id))
        return render_template("result.html", job=snapshot)

    @app.errorhandler(413)
    def too_large(_error):
        return render_template("index.html", error="The file is larger than 20 MB.", max_mb=MAX_UPLOAD_BYTES // (1024 * 1024), max_pages=MAX_PAGES, document_types=DOCUMENT_TYPES), 413

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=False, threaded=True)
