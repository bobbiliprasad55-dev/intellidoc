from __future__ import annotations

import json
import argparse
import sys
import time
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clause_analysis import AnalysisError, analyze_gold_loan  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", nargs="?", default="sample_typed.pdf")
    parser.add_argument("--summary", action="store_true", help="Print timing and concise actual findings")
    sample = ROOT / "samples" / Path(parser.parse_args().sample).name
    load_started = time.perf_counter()
    with pymupdf.open(sample) as document:
        pages = [{"number": number, "text": page.get_text("text")} for number, page in enumerate(document, 1)]
    extraction_seconds = time.perf_counter() - load_started

    def progress(update: dict) -> None:
        print(json.dumps({key: update[key] for key in ("phase", "clauses_done", "clauses_total", "detail") if key in update}, ensure_ascii=True), flush=True)

    started = time.perf_counter()
    try:
        analysis = analyze_gold_loan(pages, progress=progress)
    except AnalysisError as exc:
        print(json.dumps({"error": str(exc), "elapsed_seconds": round(time.perf_counter() - started, 2)}), flush=True)
        return 1
    result = {"sample": sample.name, "page_text_load_seconds": round(extraction_seconds, 3),
              "elapsed_seconds": round(time.perf_counter() - started, 3), "analysis": analysis}
    if parser.parse_args().summary:
        result["analysis"] = {**{key: analysis[key] for key in ("model", "num_ctx", "total_clauses", "risk", "timings")},
                              "findings": [{key: finding[key] for key in ("finding_type", "page", "clause_number", "title", "risk_level", "source_quote", "quotes") if key in finding} for finding in analysis["findings"]]}
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
