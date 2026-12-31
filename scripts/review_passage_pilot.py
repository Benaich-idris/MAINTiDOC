"""MAINTiDOC F2 passage-level human review (V1 or V2 candidate pilots).

Run from MAINTiDOC root:
  poetry run python scripts/review_passage_pilot.py
  poetry run python scripts/review_passage_pilot.py --summary

Keep generate_finetuning_candidates.py in scripts/. Decisions are separate
from immutable candidates and linked to their canonical hashes.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from generate_finetuning_candidates import (
    sha, canonical_digest, jsonl, normalize, select_corpus, load_corpus,
    make_splits, evidence, verify_actual_page,
)

ALLOWED = {"approved", "rejected", "needs_correction", "pending"}


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def locate(root, given):
    base = (root/"data/annotations/finetuning").resolve()
    if given:
        out = (root/given).resolve()
    else:
        choices = [p for p in base.glob("passage_pilot_*") if (p/"pilot_report.json").is_file()]
        if not choices:
            raise ValueError("No completed passage pilot found")
        out = max(choices, key=lambda p: p.name.rsplit("_",1)[-1]).resolve()
    if not out.is_relative_to(base):
        raise ValueError("Choose a pilot in the private fine-tuning directory")
    for name in ("pilot_config.json","pilot_report.json","split_manifest.json","candidates.jsonl"):
        if not (out/name).is_file():
            raise ValueError(f"Missing candidate pilot file: {name}")
    return out


def validate(root,pilot):
    cfg=json.loads((pilot/"pilot_config.json").read_text(encoding="utf-8"))
    corpus=select_corpus(root,Path(cfg["corpus"]))
    if sha(corpus/"corpus_manifest.json")!=cfg["manifest_sha256"]:
        raise ValueError("Corpus manifest changed since generation")
    docs,passages=load_corpus(root,corpus)
    mapping={p["chunk_id"]:p for p in passages}
    splits=make_splits(docs)
    saved=json.loads((pilot/"split_manifest.json").read_text(encoding="utf-8"))
    expected=[{"source_id":d["source_id"],"document_sha256":h,"equipment_family":d["equipment_family"],"split":splits[h]}
              for h,d in docs.items()]
    if sorted(saved,key=lambda d:d["document_sha256"])!=sorted(expected,key=lambda d:d["document_sha256"]):
        raise ValueError("Split manifest mismatch")
    rows=jsonl(pilot/"candidates.jsonl")
    count=json.loads((pilot/"pilot_report.json").read_text(encoding="utf-8"))["pending_candidates"]
    if count!=len(rows):raise ValueError("Pilot candidate count mismatch")
    ids=set();checked=set()
    for row in rows:
        cid=row.get("candidate_id")
        if not isinstance(cid,str) or cid in ids or not cid:
            raise ValueError("Invalid or duplicate candidate ID")
        ids.add(cid)
        if row.get("review_status")!="pending" or row.get("training_eligible") is not False:
            raise ValueError(f"Candidate has been modified: {cid}")
        q=row.get("query");quote=row.get("answer_quote")
        if not isinstance(q,str) or not q.strip() or not isinstance(quote,str) or not quote.strip():
            raise ValueError(f"Missing query or quote: {cid}")
        for side in ("positive","negative"):
            e=row[side]
            p=mapping.get(e.get("chunk_id"))
            if not p or e!=evidence(p):
                raise ValueError(f"Passage evidence mismatch: {cid} {side}")
            if splits[e["document_sha256"]]!=row.get("split") or row.get("split")!="train":
                raise ValueError(f"Unexpected split: {cid}")
            if p["chunk_id"] not in checked:
                verify_actual_page(root,p)
                checked.add(p["chunk_id"])
        if row["positive"]["chunk_id"]==row["negative"]["chunk_id"]:
            raise ValueError(f"Positive and negative identical: {cid}")
        if normalize(quote) not in normalize(row["positive"]["text"]):
            raise ValueError(f"Supporting quote not found in positive: {cid}")
        if normalize(quote).casefold() in normalize(row["negative"]["text"]).casefold():
            raise ValueError(f"Negative contains supporting quote: {cid}")
    return rows


def read_decisions(path,rows):
    if not path.exists():return {}
    data=json.loads(path.read_text(encoding="utf-8"))
    current={r["candidate_id"]:canonical_digest(r) for r in rows}
    for cid,d in data.items():
        if d.get("candidate_sha256")!=current.get(cid) or d.get("decision") not in ALLOWED:
            raise ValueError(f"Saved decision does not match candidate {cid}")
    return data


def show(row,i,total):
    print("\n"+"="*72)
    print(f"Candidate {i}/{total} | {row['candidate_id']}")
    print("QUESTION:",row["query"])
    print("EXACT ANSWER ANCHOR:",row["answer_quote"])
    for kind in ("positive","negative"):
        e=row[kind]
        print(f"\n--- {kind.upper()} | {e['source_id']} | PDF page {e['page_number']} ---")
        print("PDF:",e["source_path"])
        print(e["text"])
    print("\nApprove ONLY if question is clear, specific, and supported completely by the positive;")
    print("negative is technical and related but does NOT answer it, even with paraphrasing.")
    print("Check the original PDF page for tables, context, numbers, or ambiguous extraction.")
    print("Do not approve unsafe or garbled instructions. A matching quote alone is insufficient.")
    print("a=approve | r=reject | c=needs correction | p=skip | q=save and quit")


def summary(rows,decisions):
    approved=[r for r in rows if decisions.get(r["candidate_id"],{}).get("decision")=="approved"]
    counts=Counter(decisions.get(r["candidate_id"],{}).get("decision","pending") for r in rows)
    return {
      "candidate_count":len(rows),
      "review_status_counts":{s:counts[s] for s in sorted(ALLOWED)},
      "approved_by_family":dict(Counter(r["positive"]["equipment_family"] for r in approved)),
      "approved_distinct_positive_passages":len({r["positive"]["chunk_id"] for r in approved}),
      "approved_distinct_negative_passages":len({r["negative"]["chunk_id"] for r in approved}),
      "approved_document_count":len({r["positive"]["document_sha256"] for r in approved}),
      "approved_fraction":round(len(approved)/len(rows),4) if rows else 0.0,
      "full_training_dataset_exported":False,
      "note":"Human decisions apply to these pilot candidates only, not unreviewed examples, full-dataset validity or industrial safety."
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",type=Path)
    parser.add_argument("--summary",action="store_true")
    parser.add_argument("--revisit",action="store_true")
    args=parser.parse_args()
    root=Path.cwd().resolve()
    print("MAINTiDOC — F2 PASSAGE PILOT HUMAN REVIEW",flush=True)
    pilot=locate(root,args.pilot)
    print("Pilot:",pilot.relative_to(root),flush=True)
    rows=validate(root,pilot)
    path=pilot/"passage_review_decisions.json"
    decisions=read_decisions(path,rows)
    print(f"Verified source links: {len(rows)} candidate pairs | Saved decisions: {len(decisions)}")
    if not args.summary:
        try:
            for i,r in enumerate(rows,1):
                cid=r["candidate_id"]
                prior=decisions.get(cid,{}).get("decision","pending")
                if prior!="pending" and not args.revisit:continue
                show(r,i,len(rows))
                if args.revisit:print("Previous decision:",prior)
                while True:
                    choice=input("Decision: ").strip().lower()
                    if choice in ("a","r","c","p","q"):break
                if choice=="q":break
                if choice=="p":continue
                decision={"a":"approved","r":"rejected","c":"needs_correction"}[choice]
                notes=input("Review notes (optional for approval): ").strip()
                while decision!="approved" and not notes:notes=input("Please state the reason: ").strip()
                decisions[cid]={"candidate_sha256":canonical_digest(r),"decision":decision,
                                "notes":notes,"reviewed_at_utc":datetime.now(timezone.utc).isoformat()}
                save(path,decisions)
                print("Saved:",decision)
        except (KeyboardInterrupt,EOFError):
            print("\nReview paused. Saved decisions retained.")
    report=summary(rows,decisions)
    save(pilot/"passage_review_report.json",report)
    print("\nREVIEW SUMMARY")
    print(json.dumps(report,indent=2,ensure_ascii=False))
    print("No existing candidates, PDFs, indexes or models modified.")


if __name__=="__main__":
    main()
