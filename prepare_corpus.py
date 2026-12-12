"""Part A - Step 1: Domain Data Collection & Cleaning (SEBI Investment Regulations).

Extracts text page-by-page from raw_pdfs/*.pdf, applies:
  1. Length filter (minimum characters per page)
  2. Deduplication (exact SHA-256 on normalized text + near-duplicate Jaccard on 5-word shingles)
  3. Language filter (English-only via langdetect with fixed seed)

Saves each cleaned document as domain_corpus/<name>.txt and prints/saves
before-and-after statistics for every cleaning step.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

from langdetect import DetectorFactory, LangDetectException, detect
from pypdf import PdfReader

# Ensure deterministic language detection
DetectorFactory.seed = 0

RAW_PDF_DIR = Path("raw_pdfs")
OUT_DIR = Path("domain_corpus")
STATS_PATH = Path("corpus_stats.json")

# Justified thresholds:
# - MIN_PAGE_CHARS = 200 removes blank pages, cover/divider stubs, and sparse boilerplate
#   while retaining short schedules, definitions, or annexure pages.
# - JACCARD_THRESHOLD = 0.85 catches near-duplicate pages (e.g., identical forms/schedules
#   differing only by a page number or footnote) without dropping distinct regulations.
MIN_PAGE_CHARS = 200
SHINGLE_SIZE = 5
JACCARD_THRESHOLD = 0.85


def normalize_whitespace(text: str) -> str:
    """Collapse repeated horizontal spaces and normalize line endings."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_for_dedup(text: str) -> str:
    """Lowercase alphanumeric normalization used for duplicate checks."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def word_shingles(norm_text: str, k: int = SHINGLE_SIZE) -> Set[str]:
    words = norm_text.split()
    if len(words) < k:
        return {norm_text} if norm_text else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def is_english(text: str) -> bool:
    """Return True if langdetect classifies the page text as English ('en')."""
    sample = text[:2000].strip()
    if not sample:
        return False
    try:
        return detect(sample) == "en"
    except LangDetectException:
        return False


def compute_stats(docs: Dict[str, List[Tuple[int, str]]]) -> Dict[str, int]:
    """Compute document count, total pages, total words, and total characters."""
    non_empty_docs = {k: v for k, v in docs.items() if v}
    pages = sum(len(v) for v in non_empty_docs.values())
    words = sum(len(text.split()) for v in non_empty_docs.values() for _, text in v)
    chars = sum(len(text) for v in non_empty_docs.values() for _, text in v)
    return {
        "num_docs": len(non_empty_docs),
        "total_pages": pages,
        "total_words": words,
        "total_chars": chars,
    }


def main() -> None:
    pdf_paths = sorted(RAW_PDF_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDFs found in {RAW_PDF_DIR.resolve()}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale txt files before writing fresh output
    for old_txt in OUT_DIR.glob("*.txt"):
        old_txt.unlink()

    # Step 0: Raw page-by-page extraction
    docs: Dict[str, List[Tuple[int, str]]] = {}
    per_pdf_raw: Dict[str, int] = {}
    for pdf_path in pdf_paths:
        reader = PdfReader(str(pdf_path))
        pages: List[Tuple[int, str]] = []
        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = normalize_whitespace(raw_text)
            pages.append((page_idx, cleaned))
        docs[pdf_path.stem] = pages
        per_pdf_raw[pdf_path.stem] = len(pages)

    stage_stats: List[Dict[str, object]] = []

    raw_stat = compute_stats(docs)
    stage_stats.append({"stage": "0_raw_extraction", **raw_stat})

    # Step 1: Length filter (per page)
    length_filtered: Dict[str, List[Tuple[int, str]]] = {}
    removed_short_examples: List[Tuple[str, int, int]] = []
    for doc_name, pages in docs.items():
        kept = []
        for page_num, text in pages:
            if len(text) >= MIN_PAGE_CHARS:
                kept.append((page_num, text))
            else:
                removed_short_examples.append((doc_name, page_num, len(text)))
        length_filtered[doc_name] = kept

    len_stat = compute_stats(length_filtered)
    stage_stats.append({"stage": f"1_length_filter (>={MIN_PAGE_CHARS} chars)", **len_stat})

    # Step 2: Deduplication (exact SHA-256 + near-duplicate Jaccard on 5-word shingles)
    seen_hashes: Set[str] = set()
    seen_shingles: List[Tuple[str, int, Set[str]]] = []
    deduped: Dict[str, List[Tuple[int, str]]] = {}
    exact_dups = 0
    near_dups = 0

    for doc_name, pages in length_filtered.items():
        kept = []
        for page_num, text in pages:
            norm = normalize_for_dedup(text)
            digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                exact_dups += 1
                continue

            shingles = word_shingles(norm)
            is_near_dup = False
            for _, _, prev_shingles in seen_shingles:
                if jaccard_similarity(shingles, prev_shingles) >= JACCARD_THRESHOLD:
                    is_near_dup = True
                    break

            if is_near_dup:
                near_dups += 1
                continue

            seen_hashes.add(digest)
            seen_shingles.append((doc_name, page_num, shingles))
            kept.append((page_num, text))
        deduped[doc_name] = kept

    dedup_stat = compute_stats(deduped)
    stage_stats.append(
        {
            "stage": f"2_deduplication (SHA-256 + Jaccard>={JACCARD_THRESHOLD})",
            "exact_dups_removed": exact_dups,
            "near_dups_removed": near_dups,
            **dedup_stat,
        }
    )

    # Step 3: Language filter (English only via langdetect)
    english_only: Dict[str, List[Tuple[int, str]]] = {}
    non_english_removed: List[Tuple[str, int]] = []
    for doc_name, pages in deduped.items():
        kept = []
        for page_num, text in pages:
            if is_english(text):
                kept.append((page_num, text))
            else:
                non_english_removed.append((doc_name, page_num))
        english_only[doc_name] = kept

    lang_stat = compute_stats(english_only)
    stage_stats.append(
        {
            "stage": "3_language_filter (langdetect == 'en')",
            "non_english_removed": len(non_english_removed),
            **lang_stat,
        }
    )

    # Save cleaned .txt files
    per_doc_summary = []
    for doc_name, pages in sorted(english_only.items()):
        if not pages:
            continue
        out_path = OUT_DIR / f"{doc_name}.txt"
        content = "\n\n".join(f"--- Page {pnum} ---\n{text}" for pnum, text in pages) + "\n"
        out_path.write_text(content, encoding="utf-8")
        per_doc_summary.append(
            {
                "document": doc_name,
                "raw_pages": per_pdf_raw[doc_name],
                "kept_pages": len(pages),
                "words": sum(len(t.split()) for _, t in pages),
                "chars": sum(len(t) for _, t in pages),
                "txt_file": str(out_path),
            }
        )

    # Identify which step reduced the corpus the most (by pages)
    reductions = [
        (
            "Length filter",
            raw_stat["total_pages"] - len_stat["total_pages"],
            raw_stat["total_words"] - len_stat["total_words"],
        ),
        (
            "Deduplication",
            len_stat["total_pages"] - dedup_stat["total_pages"],
            len_stat["total_words"] - dedup_stat["total_words"],
        ),
        (
            "Language filter",
            dedup_stat["total_pages"] - lang_stat["total_pages"],
            dedup_stat["total_words"] - lang_stat["total_words"],
        ),
    ]
    top_reducer = max(reductions, key=lambda x: (x[1], x[2]))

    summary = {
        "config": {
            "min_page_chars": MIN_PAGE_CHARS,
            "shingle_size": SHINGLE_SIZE,
            "jaccard_threshold": JACCARD_THRESHOLD,
            "language_detector": "langdetect (seed=0)",
        },
        "stage_stats": stage_stats,
        "reductions": [
            {"step": name, "pages_removed": p_rm, "words_removed": w_rm}
            for name, p_rm, w_rm in reductions
        ],
        "largest_reduction_step": {
            "step": top_reducer[0],
            "pages_removed": top_reducer[1],
            "words_removed": top_reducer[2],
        },
        "per_document": per_doc_summary,
        "meets_300_page_minimum_raw": raw_stat["total_pages"] >= 300,
        "meets_300_page_minimum_cleaned": lang_stat["total_pages"] >= 300,
    }
    STATS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print formatted report
    print("\n=== Corpus Cleaning Pipeline Report ===")
    print(f"{'Stage':<48} {'Docs':>5} {'Pages':>7} {'Words':>10} {'Chars':>12}")
    print("-" * 86)
    for row in stage_stats:
        print(
            f"{row['stage']:<48} {row['num_docs']:>5} {row['total_pages']:>7} "
            f"{row['total_words']:>10,} {row['total_chars']:>12,}"
        )

    print("\n=== Reductions per Step ===")
    for name, p_rm, w_rm in reductions:
        print(f"  - {name:<18}: {p_rm:>4} pages removed, {w_rm:>8,} words removed")
    print(
        f"  -> Largest reduction: {top_reducer[0]} "
        f"({top_reducer[1]} pages, {top_reducer[2]:,} words)"
    )
    print(f"  -> Exact dups removed: {exact_dups} | Near dups removed: {near_dups}")
    print(f"  -> Non-English pages removed: {len(non_english_removed)}")

    print("\n=== Per-Document Output (domain_corpus/) ===")
    print(f"{'Document':<34} {'Raw':>5} {'Kept':>6} {'Words':>9}")
    print("-" * 58)
    for d in per_doc_summary:
        print(
            f"{d['document']:<34} {d['raw_pages']:>5} {d['kept_pages']:>6} {d['words']:>9,}"
        )

    print(
        f"\n300-page minimum check: raw={raw_stat['total_pages']} pages "
        f"({'PASS' if raw_stat['total_pages'] >= 300 else 'FAIL'}), "
        f"cleaned={lang_stat['total_pages']} pages "
        f"({'PASS' if lang_stat['total_pages'] >= 300 else 'FAIL'})"
    )


if __name__ == "__main__":
    main()
