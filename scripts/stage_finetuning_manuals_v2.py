"""Stage official manuals for local permission review; never index or train."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
CATALOG = Path(__file__).with_name("maintidoc_manual_catalog_v3.csv")
HOSTS = {
    "static.weg.net", "support.industry.siemens.com",
    "cache.industry.siemens.com",
    "download.sew-eurodrive.com", "library.e.abb.com",
    "www.baldor.com", "www.leroy-somer.com",
    "api.grundfos.com", "www.xylem.com",
}
FAMILIES = {"motors", "pumps"}
MAX_BYTES = 80 * 1024 ** 2
FIELDS = [
    "source_id", "equipment_family", "manufacturer", "document_title",
    "filename", "source_url", "permission_status", "permission_basis",
    "download_status", "page_count", "sha256", "staged_path",
    "duplicate_of", "promotion_status", "error",
]


def check_url(url):
    p = urlsplit(url)
    if p.scheme != "https" or p.hostname not in HOSTS or p.username or p.password or p.port not in (None, 443):
        raise ValueError(f"URL outside accepted official HTTPS hosts: {url}")


class OfficialRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect_pdf(path):
    import pymupdf
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("PDF exceeds 80 MiB review limit")
    with path.open("rb") as f:
        if b"%PDF-" not in f.read(1024):
            raise ValueError("Not a PDF")
    with pymupdf.open(path) as doc:
        if not doc.is_pdf or doc.needs_pass or not doc.page_count:
            raise ValueError("Empty, encrypted or unreadable PDF")
        # Detect scanned-only manuals; full text quality still requires review.
        sample = sorted({0, doc.page_count // 2, doc.page_count - 1})
        has_text = any(len(doc[i].get_text().strip()) >= 40 for i in sample)
        return digest(path), doc.page_count, has_text


def fetch(url, path):
    check_url(url)
    opener = build_opener(OfficialRedirects())
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".download-", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as out:
            request = Request(url, headers={"User-Agent": "MAINTiDOC academic manual review/1.0", "Accept": "application/pdf"})
            with opener.open(request, timeout=45) as response:
                check_url(response.geturl())
                size = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise ValueError("Download exceeds 80 MiB review limit")
                    out.write(chunk)
        inspect_pdf(tmp)
        if path.exists():
            raise FileExistsError(path)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_catalog(path):
    rows = read_csv(path)
    ids, paths = set(), set()
    for row in rows:
        ident = row["source_id"]
        family = row["equipment_family"]
        filename = row["filename"]
        if not re.fullmatch(r"[MP][0-9]{2}", ident) or ident in ids:
            raise ValueError(f"Invalid or duplicate source ID: {ident}")
        if family not in FAMILIES or (family, filename) in paths:
            raise ValueError(f"Invalid family or duplicate filename: {filename}")
        if not re.fullmatch(r"[a-z0-9_]+\.pdf", filename):
            raise ValueError(f"Unsafe filename: {filename}")
        check_url(row["source_url"])
        ids.add(ident)
        paths.add((family, filename))
    return rows


def raw_hashes(root):
    found = {}
    for file in sorted((root / "data" / "raw").rglob("*")):
        if file.is_file() and file.suffix.lower() == ".pdf":
            found[digest(file)] = file.relative_to(root).as_posix()
    return found


def stage(root, catalog, limit=None):
    base = root / "data" / "annotations" / "finetuning_corpus_review"
    registry = base / "source_review.csv"
    previous = {r["source_id"]: r for r in read_csv(registry)} if registry.exists() else {}
    seen = raw_hashes(root)
    rows = []
    items = load_catalog(catalog)
    # Never replace an approved entry using revised catalog metadata.
    for item in items:
        old = previous.get(item["source_id"], {})
        if old.get("permission_status") == "authorized_local":
            if any(old.get(k) != item[k] for k in ("source_url", "equipment_family", "filename")):
                raise ValueError(f"Approved entry {item['source_id']} changed; review separately.")
    for item in items:
        row = {key: "" for key in FIELDS}
        row.update({k: item[k] for k in FIELDS if k in item})
        row["permission_status"] = "pending"
        row["promotion_status"] = "not_promoted"
        path = base / "pdfs" / row["equipment_family"] / row["filename"]
        row["staged_path"] = path.relative_to(root).as_posix()
        old = previous.get(row["source_id"], {})
        try:
            if path.exists() and old.get("source_url") and old["source_url"] != row["source_url"]:
                raise ValueError("Source URL changed; move the cached PDF aside before staging again")
            if not path.exists():
                if limit is not None and limit <= 0:
                    row["download_status"] = "not_attempted"
                    rows.append(row)
                    continue
                if limit is not None:
                    limit -= 1
                print(f"[{row['source_id']}] Downloading {row['filename']}", flush=True)
                fetch(row["source_url"], path)
            else:
                print(f"[{row['source_id']}] Reusing cached PDF", flush=True)
            sha, pages, has_text = inspect_pdf(path)
            row["sha256"], row["page_count"] = sha, str(pages)
            # No approval is carried over to a different file or URL.
            if old.get("sha256") == sha and old.get("source_url") == row["source_url"]:
                row["permission_status"] = old.get("permission_status") or "pending"
                row["permission_basis"] = old.get("permission_basis", "")
                row["promotion_status"] = old.get("promotion_status") or "not_promoted"
            if sha in seen:
                row["download_status"] = "duplicate"
                row["duplicate_of"] = seen[sha]
            else:
                row["download_status"] = "ready_for_review" if has_text else "ocr_review_required"
                seen[sha] = row["staged_path"]
        except Exception as exc:
            row["download_status"] = "failed"
            row["error"] = str(exc)
        print(f"[{row['source_id']}] {row['download_status']} | {row['page_count'] or '-'} pages", flush=True)
        rows.append(row)
    if registry.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = registry.with_name(f"source_review_backup_{stamp}.csv")
        shutil.copy2(registry, backup)
        print(f"Previous registry saved: {backup}")
    write_csv(registry, rows)
    report = {"catalog_candidates": len(rows), "download_status": dict(Counter(r["download_status"] for r in rows)),
              "ready_by_family": dict(Counter(r["equipment_family"] for r in rows if r["download_status"] == "ready_for_review")),
              "approved_ready": sum(r["permission_status"] == "authorized_local" and bool(r["permission_basis"].strip()) and r["download_status"] == "ready_for_review" for r in rows),
              "verified_training_triplets_added": 0}
    (base / "staging_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Review registry: {registry}")
    print("No raw corpus, existing annotations, vectors or models modified.")
    return rows


def promote(root, catalog):
    base = root / "data" / "annotations" / "finetuning_corpus_review"
    registry = base / "source_review.csv"
    rows = read_csv(registry)
    items = {r["source_id"]: r for r in load_catalog(catalog)}
    seen = raw_hashes(root)
    count = 0
    for row in rows:
        if row["permission_status"] != "authorized_local" or not row["permission_basis"].strip():
            continue
        try:
            item = items[row["source_id"]]
            for key in ("source_url", "equipment_family", "filename"):
                if item[key] != row[key]:
                    raise ValueError("Catalog changed; stage and review again")
            src = base / "pdfs" / item["equipment_family"] / item["filename"]
            sha, pages, has_text = inspect_pdf(src)
            if sha != row["sha256"] or str(pages) != row["page_count"]:
                raise ValueError("PDF changed; stage and review again")
            if not has_text:
                raise ValueError("OCR review required")
            dest = root / "data" / "raw" / item["equipment_family"] / item["filename"]
            if sha in seen:
                row["promotion_status"] = "already_in_corpus"
                continue
            if row["download_status"] != "ready_for_review":
                raise ValueError("Source not ready for promotion")
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation prevents overwriting existing raw manuals.
            with src.open("rb") as inp:
                with dest.open("xb") as out:
                    try:
                        shutil.copyfileobj(inp, out)
                    except BaseException:
                        out.close()
                        dest.unlink(missing_ok=True)
                        raise
            seen[sha] = dest.relative_to(root).as_posix()
            row["promotion_status"] = "promoted"
            row["error"] = ""
            count += 1
        except Exception as exc:
            row["promotion_status"] = "blocked"
            row["error"] = str(exc)
    write_csv(registry, rows)
    print(f"New authorized manuals copied to raw corpus: {count}")
    print("No indexing or training performed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download-for-review", action="store_true")
    mode.add_argument("--promote-authorized", action="store_true")
    parser.add_argument("--limit", type=int, help="Maximum new downloads this run")
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.promote_authorized):
        parser.error("--limit must be positive and is only for staging")
    if args.download_for_review:
        stage(ROOT, args.catalog, args.limit)
    else:
        promote(ROOT, args.catalog)


if __name__ == "__main__":
    main()
