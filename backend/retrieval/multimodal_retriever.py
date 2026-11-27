
import os

import torch

from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

from search_pdf_images import (
    initialize_clip,
    search_images,
)


class MultimodalRetriever:
    """
    Retrieve text passages and relevant images
    from MAINTiDOC's PostgreSQL vector indexes.
    """

    def __init__(self):
        password = os.getenv("MAINTIDOC_PG_PASSWORD")

        if not password:
            raise RuntimeError(
                "MAINTIDOC_PG_PASSWORD is not configured."
            )

        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Using device: {self.device}")

        print("Loading BGE-M3...")
        self.embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-m3",
            device=self.device,
            embed_batch_size=4,
        )

        print("Connecting to PGVector text index...")
        self.text_store = PGVectorStore.from_params(
            database="maintidoc",
            host="127.0.0.1",
            port=5433,
            user="maintidoc",
            password=password,
            table_name="maintidoc_full_documents",
            embed_dim=1024,
            use_jsonb=True,
            perform_setup=True,
        )

        self.text_index = VectorStoreIndex.from_vector_store(
            vector_store=self.text_store,
            embed_model=self.embed_model,
        )

        print("Loading CLIP...")
        (
            self.clip_processor,
            self.clip_model,
            self.clip_device,
        ) = initialize_clip()

        print("Multimodal retriever ready.")

    def retrieve(self, query, text_top_k=5, image_top_k=3):

        print(f"\nQuery: {query}")

        # Text retrieval
        text_retriever = self.text_index.as_retriever(
            similarity_top_k=text_top_k
        )

        text_nodes = text_retriever.retrieve(query)

        texts = []

        for node in text_nodes:
            texts.append({
                "score": float(node.score or 0),
                "text": node.node.get_content(),
                "metadata": node.node.metadata,
            })

        # Image retrieval
        images = search_images(
            query=query,
            processor=self.clip_processor,
            model=self.clip_model,
            device=self.clip_device,
            top_k=image_top_k,
        )

        return {
            "query": query,
            "text_results": texts,
            "image_results": images,
        }


def main():
    retriever = MultimodalRetriever()

    query = (
        "How is a Grundfos CR pump installed "
        "and what components are involved?"
    )

    results = retriever.retrieve(query)

    print("\n" + "=" * 60)
    print("TEXT RESULTS")
    print("=" * 60)

    for i, item in enumerate(
        results["text_results"], 1
    ):
        print(f"\n--- TEXT #{i} ---")
        print(f"Score: {item['score']:.4f}")
        print(
            "Page:",
            item["metadata"].get("page_label"),
        )
        print(item["text"][:500])

    print("\n" + "=" * 60)
    print("IMAGE RESULTS")
    print("=" * 60)

    for i, item in enumerate(
        results["image_results"], 1
    ):
        print(f"\n--- IMAGE #{i} ---")
        print(f"Score: {item['similarity']:.4f}")
        print(f"Page: {item['page_number']}")
        print(f"Path: {item['image_path']}")
        print(f"Description: {item['description']}")


if __name__ == "__main__":
    main()
