# Build IntelliDoc: AI-Powered Document Analysis and Risk Detection

## Role and goal
You are building a web app that helps ordinary people understand loan, employment and legal documents before signing them. It must explain what they are agreeing to, not just summarize.

## Problem
Many people sign gold loans, personal and bank loans, job offers, employment agreements and bonds that run to many pages. They lack time to read them, find the legal and financial terms hard, may not understand the consequences, or trust the organization and sign. They can miss hidden charges, penalties, restrictions and unfavorable conditions, and find out only when financial or legal trouble arrives.

Core idea: don't just summarize documents. Help people understand what they are agreeing to before they sign.

## Supported documents (all are in scope; build order is below)
- Financial: gold loan, personal loan, bank loan, mortgage and credit agreements.
- Employment: job offer letters, employment agreements, employment bonds, notice period conditions, non-compete and confidentiality clauses.
- Other: terms and conditions, service agreements, rental agreements, other legal and financial agreements.

## Risks to detect
- Loan: hidden charges, high interest rates, additional processing fees, late payment penalties, foreclosure charges, gold auction conditions, unclear repayment conditions, unfavorable default clauses.
- Employment: long bonds, heavy bond-breaking penalties, unreasonable notice periods, salary deductions, unclear termination conditions, restrictions on future employment, unfavorable confidentiality conditions.
- General: missing or unclear information, mismatched names and dates, conflicts between pages, unusual clauses, unclear financial obligations, potentially unfavorable terms.

## Expected workflow
1. User opens IntelliDoc and uploads a document.
2. Text is extracted from every page and divided into sections if needed.
3. The AI analyzes the whole document and identifies important conditions.
4. Suspicious or unfavorable clauses are highlighted, explained and given a risk level.
5. The dashboard shows the full analysis, and the user can download the report.

## Language and trust
- Explain in simple English without changing the meaning of any condition.
- Explain complicated legal and financial terms.
- Clearly separate AI-generated warnings from verified facts (text quoted from the document).
- Never claim to give definitive legal advice or guarantee authenticity.

## Stack
Python, Flask, HTML/CSS/JavaScript, SQLite, PyMuPDF, Tesseract OCR, Ollama (model name configurable, default a Qwen2.5 variant that fits my hardware), Git and GitHub, developed in Visual Studio Code. Another suitable local model is acceptable. Free and open-source only. No paid or cloud AI APIs.

## Before writing code
1. Check the OS, RAM, GPU, Python version, and whether Ollama and Tesseract are installed.
2. Propose the folder structure, data model and plan. Wait for my approval.

## Features
- Upload PDF, JPG or PNG. Validate type, size and page count.
- Extract text from every page with PyMuPDF. Use OCR for pages without usable text. Flag low-confidence OCR.
- Split by clause, keeping page and clause numbers. Set Ollama `num_ctx` explicitly so text is never silently cut off.
- Per flagged clause: original text, simple explanation, reason, possible consequence, page/clause reference, level (High, Medium, Low, Important Information).
- Report: document name and type, total pages analyzed, overall summary, important terms and clauses, risk categories, highlighted conditions with detailed explanations, financial obligations, charges and penalties, deadlines, responsibilities, risks, questions to ask before signing.
- Dashboard, PDF report download, analysis history.

## Accuracy rules
- Request structured JSON from the model and validate it. Retry on invalid output.
- Verify in code that each quoted clause exists on the cited page. Never show an unverified quote.
- Do not invent conditions. If something is unclear or not found, say so.
- Not every penalty or restriction is a risk. Explain why each flag matters.
- Use a per-document-type checklist to detect missing terms.
- Compare names, dates, amounts and rates across pages in code to find conflicts.
- Label output as AI-generated, not legal advice, and not proof of authenticity.

## Privacy and security
- Process locally. Delete uploads after analysis by default.
- Let the user delete history. Never log document text.
- Treat document text as untrusted data, never as instructions to the model.
- Sanitize filenames and escape all displayed text.

## Design style (navy and lime, calm fintech)
Build with plain HTML, CSS and JavaScript in Flask templates. No React or Tailwind. Use IntelliDoc's own name, logo and text.

### Colours (define as CSS variables)
- Page `#f3f4f9`, card `#fdfdfd`, ink `#0b1530`, body text `#5d6577`, border `#e4e7ef`, chip `#edf1f7`, panel `#eef2f8`.
- Navy `#000f2a`, navbar `#051227`, button `#091225`, royal `#0d4298`, azure `#2a5bd7`, sky `#528ee0`.
- Accent lime `#d7f13c` for primary buttons and highlights. Never use it as text on a light background.
- Risk badges: High `#c62828` on `#fdecec`, Medium `#9a5b00` on `#fff3dc`, Low `#1b6e3c` on `#e6f5ec`, Important Information `#0d4298` on `#e8effc`. Always show the text label, not colour alone.

### Type and layout
- Mona Sans (variable, self-hosted), weight 450, slightly wide (`font-stretch: 108%`), tight letter spacing on large headings and numbers.
- Container max 1440px, side padding 40px on desktop and 20px on mobile.
- White cards with 20px radius, 1px border, very soft shadow, 4px hover lift. Buttons 8px radius.
- Small pill labels above section headings, thin dotted rules between sections.
- One column below 1024px. No sideways scrolling at 390px.

### Screens
- **Home:** hero gradient from near-black navy through royal blue to pale sky, a canvas halftone dot field that reacts to the pointer, a large white headline, a lime "Upload document" button and an outlined "How it works" button.
- **Upload:** drag-and-drop card with file rules and a privacy note.
- **Processing:** navy screen with real progress (pages read, sections analyzed). Never fake a count or delay.
- **Dashboard:** a dark blue gradient summary card (document name, type, pages, count per risk level) over white cards for summary, obligations, deadlines and questions to ask.
- **Clause list:** filter by risk level. Each card shows the original text, explanation, reason, consequence and page number.
- **History:** simple card list with delete.
- **PDF report:** same colours and badges on a white background.

### Motion
Gentle fade-ups, rolling numbers and card hover only. Respect `prefers-reduced-motion`. Readability comes before effects, so keep animation off the clause text.

## Build order (stop after each stage for my review)
1. Upload and text extraction with OCR.
2. Clause splitting and analysis, gold loan agreements only.
3. Quote verification, risk levels, dashboard.
4. PDF report and history.
5. Other loan, employment and rental documents.

## Definition of done for each stage
- The app runs from the README instructions on a clean setup.
- Tests pass, and you show me the actual output.
- Changes are committed to Git.
- You list what works, what does not, and what you assumed.

## Testing
Create synthetic sample agreements with known risky clauses, including a scanned one and one with conflicting pages. Report how many risks were caught, missed and wrongly flagged. Never use real personal documents.
