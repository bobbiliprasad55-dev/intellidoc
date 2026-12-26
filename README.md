# IntelliDoc

IntelliDoc is a local document-reading app for understanding agreements. Stage 1 provides upload, text extraction, and OCR. Stage 2 adds numbered-clause splitting and local AI analysis for gold loan agreements only.

## Requirements

- Windows with Python 3.14.8 (Flask and pytesseract are Python packages; PyMuPDF 1.26.6+ and Pillow 12 declare Python 3.14 support)
- Tesseract OCR for scanned PDFs and image uploads. Install it separately; the app does not install it.
- Ollama 0.40.26 and the local `qwen2.5:3b` model for Stage 2 gold-loan clause analysis.

## Setup

Open Command Prompt in this folder and run:

```bat
py -3.14 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the app:

```bat
python app.py
```

Open http://127.0.0.1:5000. The server listens on localhost. Uploads are held in memory and are not saved to disk. Extracted results remain in app memory until the server stops.

## Stage 2 local analysis

The app calls only the local Ollama endpoint at `127.0.0.1:11434`; it does not use a cloud model. The defaults are `OLLAMA_MODEL=qwen2.5:3b`, `OLLAMA_NUM_CTX=8192`, and `OLLAMA_TIMEOUT=180` seconds. Optional overrides can be set in the same Command Prompt before starting the app:

```bat
set OLLAMA_MODEL=qwen2.5:3b
set OLLAMA_NUM_CTX=8192
set OLLAMA_TIMEOUT=180
```

If Ollama is stopped, start the Ollama app or run `ollama serve` in a separate Command Prompt. The app shows a local-service error if it cannot connect, and a timeout message if a request takes too long. It analyzes at most three clauses per request, reports completed clause counts, and sends `num_ctx` explicitly with each request. Clause and context text have conservative size caps; oversized clauses stop with an error rather than being sent with a risk of silent truncation. A small gold-loan checklist supplies source-grounded findings for common charges, auction terms, rate changes, and repayment references. Model explanations are added only after the JSON schema and source quote checks pass.

To reproduce the real local analysis on the included fictional agreement:

```bat
.venv\Scripts\python scripts\run_sample_analysis.py
```

The output includes elapsed time, model/context settings, verified source text, and each flagged condition. JSON responses are validated and retried twice after the initial response. Every displayed source quote is checked against its cited page.

The result page puts a Python-calculated risk score and overall level above the findings. The score adds 12 for each High clause, 6 for each Medium clause, and 10 per explicit cross-clause conflict, capped at 100. The level bands are Low (0–29), Medium (30–59), and High (60–100); any High clause raises a lower overall level to Medium. It is labeled as an AI-assisted indicator, not a legal judgment or probability. Checklist results appear during processing, and local model review is limited to clauses the checklist cannot classify confidently. Model output is requested with short explanations and a 30 minute keep-alive.

For measured runs on both bundled sample agreements, use `.venv\Scripts\python scripts\run_sample_analysis.py sample_typed.pdf` or `.venv\Scripts\python scripts\run_sample_analysis.py sample_alternate.pdf`. Output includes page-text load time, per-step analysis timings, and per-batch model timings when a model call is needed.

## Tesseract setup

Install the Windows Tesseract OCR engine from its maintained distribution or an approved package source, then make sure `tesseract.exe` is on PATH. The app also checks the standard `C:\Program Files\Tesseract-OCR` and `C:\Program Files (x86)\Tesseract-OCR` locations. Close and reopen Command Prompt and check:

```bat
tesseract --version
```

If it is installed elsewhere and not on PATH, set `TESSERACT_CMD` to the full path of `tesseract.exe` before starting the app. No Tesseract installer was run as part of this stage.

## Limits and privacy

- 20 MB maximum upload, 100 PDF pages maximum.
- Supported extensions: PDF, JPG/JPEG, and PNG. The app also validates that each file can be opened as its declared type.
- OCR confidence under 60%, or unavailable confidence, is visibly flagged for review.
- Low OCR confidence is a review signal, not a measure of legal accuracy.
- No document text is written to logs. Files are not persisted. Results are held in memory and disappear when the server stops.
- Do not expose the development server to the public internet.

## Tests

```bat
.venv\Scripts\activate
pytest -q
```

Tests use synthetic documents. One test runs a real OCR pass through the installed Tesseract engine; it requires the English language data (`eng.traineddata`). Another test isolates the low-confidence warning behavior with mocked OCR output.

## Later-stage data model

The planned SQLite model is: `Document` for metadata and type; `Page` for per-page extracted text, method, and OCR confidence; `Clause` for verified source text, explanations, and one of High/Medium/Low/Important Information; `Finding` as a separate record for missing expected terms and cross-page conflicts; and `Analysis` for report-level summaries, obligations, deadlines, and questions. SQLite persistence, analysis, and history are not part of Stage 1.

