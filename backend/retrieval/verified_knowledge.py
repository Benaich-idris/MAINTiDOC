
import json
import re
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parents[2]

VERIFIED_FILE = (
    BASE_DIR
    / "data"
    / "annotations"
    / "troubleshooting_verified.jsonl"
)


class VerifiedKnowledge:

    def __init__(self, embedding_model):
        self.model = embedding_model
        self.records = self.load_records()

        self.embeddings = None

        if self.records:
            texts = [
                self.record_to_text(record)
                for record in self.records
            ]

            self.embeddings = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False
            )

        print(
            f"Verified knowledge loaded: "
            f"{len(self.records)} records"
        )

    def load_records(self):

        if not VERIFIED_FILE.exists():
            print("Verified dataset not found.")
            return []

        records = []

        with VERIFIED_FILE.open(
            "r",
            encoding="utf-8-sig"
        ) as file:

            for line in file:
                if not line.strip():
                    continue

                record = json.loads(line)

                if (
                    record.get("verification_status")
                    != "human_approved"
                ):
                    continue

                # Keep ambiguous capacitor instructions
                # outside the answering system.
                if record.get("record_id") == "AUTO_0014":
                    continue

                records.append(record)

        return records

    @staticmethod
    def record_to_text(record):

        return (
            f"Equipment: {record['equipment_family']}. "
            f"Fault: {record['fault_category']}. "
            f"Cause: {record['cause']}. "
            f"Remedy: {record['corrective_action']}."
        )

    def search(
        self,
        question,
        equipment_family=None,
        fault_category=None,
        top_k=5
    ):

        if not self.records:
            return []

        query_embedding = self.model.encode(
            [question],
            normalize_embeddings=True,
            show_progress_bar=False
        )

        scores = cosine_similarity(
            query_embedding,
            self.embeddings
        )[0]

        candidates = []

        for index, record in enumerate(self.records):

            if (
                equipment_family
                and record["equipment_family"]
                != equipment_family
            ):
                continue

            if (
                fault_category
                and record["fault_category"]
                != fault_category
            ):
                continue

            candidates.append({
                **record,
                "score": float(scores[index])
            })

        candidates.sort(
            key=lambda record: record["score"],
            reverse=True
        )

        return candidates[:top_k]


def main():

    print("\nMAINTiDOC — VERIFIED KNOWLEDGE TEST")

    from semantic_search import initialize_search

    model, client = initialize_search()

    knowledge = VerifiedKnowledge(model)

    question = (
        "What causes excessive vibration "
        "in an electric motor?"
    )

    results = knowledge.search(
        question,
        equipment_family="motors",
        fault_category="motor_vibration",
        top_k=5
    )

    print("\nQUESTION:", question)
    print("\nVERIFIED EVIDENCE:")

    for index, item in enumerate(results, start=1):

        print("\n" + "-" * 60)
        print(f"RESULT #{index}")
        print("Cause:", item["cause"])
        print("Remedy:", item["corrective_action"])
        print(
            "Source:",
            item["document_id"],
            "page",
            item["page_number"]
        )
        print(
            "Similarity:",
            round(item["score"], 4)
        )


if __name__ == "__main__":
    main()
