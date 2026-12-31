"""Prepare a separate, private corpus for MAINTiDOC reranker adaptation.

Run from repo root:
    poetry run python scripts/prepare_finetuning_corpus.py --confirm-academic-use

The caller attests to the project-specific academic-use basis. This is NOT
independently verified rights-holder permission or a legal determination.
The original raw PDFs and reviewed staging PDFs are read in place. Existing
RAG chunks, indexes, source-review statuses and human reviews are not modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

ORIGINAL = {
    "motors/abb_low_voltage_motors.pdf": "ABB",
    "motors/weg_electric_motors.pdf": "WEG",
    "pumps/grundfos_cr_manual.pdf": "Grundfos",
    "pumps/grundfos_cre_manual.pdf": "Grundfos",
}
FAMILIES = {"motors", "pumps"}
TOKEN_WINDOW = 220
TOKEN_OVERLAP = 35
MIN_TOKENS = 35

# Transparent conservative language screening; no model downloads.
STOPWORDS = {
    "en": set("the and of to in for is are be with this that from can should must not on or by when if as have has which it at before after use may an".split()),
    "fr": set("le la les du des de et en pour est sont ce cette avec par dans sur une un au aux ne pas doivent avant après ou être selon".split()),
    "es": set("el la los las de del y en para es son con por una un al se no debe deben antes después como que cuando los su sus".split()),
    "pt": set("o a os as do da dos das de e em para com por uma um ao não deve devem antes após que quando seu sua".split()),
    "de": set("der die das den dem des und von zu im in für ist sind mit auf ein eine nicht muss müssen bei vor nach oder werden durch".split()),
    "it": set("il lo la i gli le di del della e in per con un una non deve devono prima dopo che quando da al nel".split()),
    "nl": set("de het een en van voor is zijn met op bij niet moet moeten door deze dit als wanneer na vóór om".split()),
}
TECHNICAL = re.compile(
    r"\b(?:install(?:ation|ing)?|maintenance|troubleshoot(?:ing)?|fault(?:s)?|"
    r"repair|bearing(?:s)?|vibration|lubrication|alignment|startup|commissioning|"
    r"inspection|noise|overheat(?:ing)?|temperature|pressure|flow|"
    r"shaft|seal(?:s)?|coupling|impeller|motor|pump|winding|voltage|"
    r"supply|rotation|overload|motor protection)\b", re.I)
CONTENTS = re.compile(r"\b(?:table of contents|contents|sommaire|inhaltsverzeichnis|índice)\b", re.I)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def permission_basis():
    return ("User reports that the academic project tutor confirmed permission for local "
            "academic training on the collected manufacturer corpus; independent rights-holder "
            "approval not verified. No public redistribution of source PDFs or extracted content.")


def load_sources(root):
    raw = root / "data/raw"
    registry = root / "data/annotations/finetuning_corpus_review/source_review.csv"
    stage = registry.parent / "pdfs"
    if not registry.is_file():
        raise ValueError("Source registry missing; run staging before corpus preparation.")
    docs = []
    for rel, manufacturer in ORIGINAL.items():
        path = raw / rel
        if not path.is_file() or not path.resolve().is_relative_to(raw.resolve()):
            raise ValueError(f"Original PDF missing or invalid: {rel}")
        docs.append({"source_id": "RAW:" + path.stem, "document_id": path.stem,
                     "manufacturer": manufacturer, "equipment_family": rel.split("/")[0],
                     "source_url": "", "source_role": "original_raw", "path": path,
                     "source_review_status": "previous_user_attestation",
                     "expected_sha256": None})
    with registry.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    expected_ids = {f"{p}{i:02d}" for p in ("M", "P") for i in range(1, 14)}
    if len(rows) != 26 or {r["source_id"] for r in rows} != expected_ids:
        raise ValueError("Expected exactly the 26 staged entries M01-M13 and P01-P13.")
    for row in rows:
        family = row["equipment_family"]
        if family not in FAMILIES or not row["source_id"].startswith("M" if family=="motors" else "P"):
            raise ValueError(f"Invalid equipment family for {row['source_id']}")
        path = root / row["staged_path"]
        if (not path.is_file() or path.suffix.lower() != ".pdf"
                or not path.resolve().is_relative_to((stage / family).resolve())):
            raise ValueError(f"Missing or invalid staged PDF: {row['source_id']}")
        if row["download_status"] != "ready_for_review":
            raise ValueError(f"Not ready for review: {row['source_id']} {row['download_status']}")
        docs.append({"source_id": row["source_id"], "document_id": path.stem,
                     "manufacturer": row["manufacturer"], "equipment_family": family,
                     "source_url": row["source_url"], "source_role": "staged",
                     "path": path, "source_review_status": row.get("permission_status", ""),
                     "expected_sha256": row.get("sha256", "")})
    seen_hashes, seen_ids = set(), set()
    for doc in docs:
        sha = digest(doc["path"])
        if doc["source_role"] == "staged" and sha != doc["expected_sha256"]:
            raise ValueError(f"Staged PDF hash changed: {doc['source_id']}")
        if sha in seen_hashes or doc["document_id"] in seen_ids:
            raise ValueError(f"Duplicate PDF or document ID: {doc['source_id']}")
        seen_hashes.add(sha)
        seen_ids.add(doc["document_id"])
        with pymupdf.open(doc["path"]) as pdf:
            if not pdf.is_pdf or pdf.needs_pass or not pdf.page_count:
                raise ValueError(f"Unreadable PDF: {doc['source_id']}")
            doc["page_count"] = pdf.page_count
        doc["document_sha256"] = sha
    if Counter(d["equipment_family"] for d in docs) != {"motors":15,"pumps":15}:
        raise ValueError("Expected a balanced 15 motor / 15 pump corpus")
    return docs


def language_hint(text):
    # Unicode word extraction; formulae/numbers are not language evidence.
    tokens = re.findall(r"[^\W\d_]+", text.lower(), flags=re.UNICODE)
    counts = {lang: sum(word in words for word in tokens) for lang, words in STOPWORDS.items()}
    ranked = sorted(counts, key=counts.get, reverse=True)
    leading, next_best = ranked[:2]
    highest = counts[leading]
    if highest < 5 or highest < 1.25 * max(1, counts[next_best]):
        return "uncertain", counts
    return leading, counts


def page_roles(text, page_number):
    if not text.strip():
        return "empty_or_image"
    content_lines = sum(bool(re.search(r"\.{3,}\s*\d+\s*$", x)) for x in text.splitlines())
    if content_lines >= 4 or (CONTENTS.search(text[:350]) and content_lines >= 2):
        return "likely_contents"
    if page_number <= 2 and len(re.findall(r"\S+", text)) < 75:
        return "likely_cover"
    return "body_or_unknown"


def windows(text, size=TOKEN_WINDOW, overlap=TOKEN_OVERLAP):
    words = list(re.finditer(r"\S+", text))
    if len(words) < MIN_TOKENS:
        return
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        # Absorb tiny trailing fragments instead of producing nearly duplicate tails.
        if len(words) - end < MIN_TOKENS:
            end = len(words)
        lo, hi = words[start].start(), words[end-1].end()
        yield lo, hi, end-start, text[lo:hi]
        if end == len(words):
            break
        start = end - overlap


def write_jsonl_line(stream, item):
    stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def extractor(root, docs, out_dir):
    reports = []
    passage_counts = Counter()
    languages = Counter()
    dedup = {}
    with (out_dir/"source_pages.jsonl").open("w", encoding="utf-8") as page_stream, \
         (out_dir/"passages.jsonl").open("w", encoding="utf-8") as passage_stream:
        for i, doc in enumerate(docs, 1):
            path = doc["path"]
            # Reject changes between manifest generation and extraction.
            if digest(path) != doc["document_sha256"]:
                raise ValueError(f"Source changed during preparation: {doc['source_id']}")
            meta = {k: v for k,v in doc.items() if k not in {"path","expected_sha256"}}
            meta["source_path"] = path.relative_to(root).as_posix()
            dc = Counter()
            print(f"[{i:02}/{len(docs)}] {doc['source_id']} | {path.name}", flush=True)
            with pymupdf.open(path) as pdf:
                for idx in range(pdf.page_count):
                    num = idx+1
                    try:
                        # Keep extraction order; no rewriting or translation.
                        text = pdf[idx].get_text("text", sort=False)
                    except Exception:
                        dc["page_extraction_failed"] += 1
                        continue
                    page_lang, _ = language_hint(text)
                    role = page_roles(text, num)
                    page_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    write_jsonl_line(page_stream, {**meta, "page_number": num, "page_text_sha256": page_sha,
                        "page_role_hint": role, "language_hint": page_lang,
                        "text": text})
                    dc["pages_extracted"] += 1
                    if not text.strip():
                        dc["empty_or_image_pages"] += 1
                        continue
                    if role in {"likely_cover","likely_contents"}: dc[role] += 1
                    for j, (lo,hi,n,fragment) in enumerate(windows(text), 1):
                        assert text[lo:hi] == fragment
                        lang, scores = language_hint(fragment)
                        languages[lang] += 1
                        p_hash = hashlib.sha256(re.sub(r"\s+"," ",fragment).strip().casefold().encode("utf-8")).hexdigest()
                        # Use source-scoped stable IDs independent of run time.
                        cid = "FT:" + doc["document_sha256"] + f":p{num}:c{j}"
                        duplicate = dedup.get(p_hash)
                        dedup.setdefault(p_hash, cid)
                        technical_count = len(TECHNICAL.findall(fragment))
                        # Candidate screening only: does NOT certify factual or technical quality.
                        candidate = lang == "en" and role == "body_or_unknown" and technical_count >= 2 and duplicate is None
                        dc["passages"] += 1
                        if duplicate: dc["exact_duplicate_passages"] += 1
                        if candidate: dc["english_technical_candidates"] += 1
                        write_jsonl_line(passage_stream, {**meta, "chunk_id": cid, "page_number": num,
                            "page_text_sha256": page_sha, "start_char": lo, "end_char": hi,
                            "whitespace_token_count": n, "text": fragment,
                            "language_hint": lang, "language_scores": scores, "page_role_hint": role,
                            "normalized_content_sha256": p_hash, "duplicate_of": duplicate,
                            "technical_term_matches": technical_count,
                            "candidate_for_generation": candidate, "review_status": "unreviewed",
                            "training_eligible": False})
            if digest(path) != doc["document_sha256"]:
                raise ValueError(f"Source changed during extraction: {doc['source_id']}")
            report = {**meta, **dict(dc)}
            reports.append(report)
            passage_counts.update(dc)
            print(f"    passages={dc['passages']} | English technical candidates={dc['english_technical_candidates']}", flush=True)
    return {
        "documents": len(docs),
        "documents_by_family": dict(Counter(d["equipment_family"] for d in docs)),
        "pdf_pages": sum(d["page_count"] for d in docs),
        "passages_by_language_hint": dict(languages),
        **dict(passage_counts),
        "verified_training_triplets": 0,
        "documents_without_english_technical_candidates": [r["source_id"] for r in reports if not r.get("english_technical_candidates")],
        "document_reports": reports,
        "note": "Candidate flags are heuristic; no OCR, language model, table reconstruction, training, splitting or triplet verification performed. Mixed-language and garbled layout need review."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--confirm-academic-use", action="store_true",
                        help="Record caller-reported academic-use basis; not rights-holder authorization.")
    args = parser.parse_args()
    if not args.confirm_academic_use:
        parser.error("Confirm the project-specific academic-use basis explicitly.")
    root = args.root.resolve()
    if not (root/"pyproject.toml").is_file() or not (root/"data").is_dir():
        parser.error("Run from MAINTiDOC root or use --root")
    docs = load_sources(root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = root/"data/annotations/finetuning"/f"corpus_{stamp}"
    dest.mkdir(parents=True, exist_ok=False)
    # Keep interrupted runs visibly incomplete; downstream must require status complete.
    status_path = dest/"corpus_report.json"
    status_path.write_text(json.dumps({"status":"incomplete"}, indent=2), encoding="utf-8")
    auth = {
        "authorization_type": "user_reported_tutor_guidance",
        "basis": permission_basis(),
        "rights_holder_permission_independently_verified": False,
        "scope": "local academic corpus preparation and training; no public redistribution",
        "source_review_registry_changed": False,
        "documents": [{**{k:v for k,v in d.items() if k!="path"},
                       "source_path": d["path"].relative_to(root).as_posix()} for d in docs],
    }
    (dest/"corpus_manifest.json").write_text(json.dumps(auth,indent=2,ensure_ascii=False), encoding="utf-8")
    print("MAINTiDOC — F2 PRIVATE CORPUS PREPARATION")
    summary = extractor(root, docs, dest)
    summary["status"] = "complete_with_page_errors" if summary.get("page_extraction_failed") else "complete"
    temp = dest/"corpus_report.tmp"
    temp.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    temp.replace(status_path)
    print("\nCORPUS PREPARATION SUMMARY")
    print(json.dumps({k:v for k,v in summary.items() if k!="document_reports"},ensure_ascii=False,indent=2))
    print(f"Private output directory: {dest.relative_to(root)}")
    print("No existing raw, staged, registry, RAG indexes or previous reviews modified.")


if __name__ == "__main__":
    main()
