
import os
from pathlib import Path

import torch

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)

from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore


# ============================================================
# MAINTiDOC — LLAMAINDEX + PGVECTOR + GPU
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

PDF_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "pumps"
    / "grundfos_cr_manual.pdf"
)

EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIMENSION = 1024

PG_TABLE_NAME = "maintidoc_full_documents"


def main():

    print("\n" + "=" * 60)
    print("MAINTiDOC — FULL PDF INDEXING WITH GPU")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Validate configuration
    # --------------------------------------------------------

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}"
        )

    password = os.getenv("MAINTIDOC_PG_PASSWORD")

    if not password:
        raise RuntimeError(
            "MAINTIDOC_PG_PASSWORD is not configured."
        )

    # --------------------------------------------------------
    # 2. Configure GPU and embedding model
    # --------------------------------------------------------

    print("\n[1/5] Configuring embedding model...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            "GPU VRAM: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    embed_model = HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL,
        device=device,
        embed_batch_size=4 if device == "cuda" else 4,
    )

    Settings.embed_model = embed_model
    Settings.llm = None

    Settings.text_splitter = SentenceSplitter(
        chunk_size=512,
        chunk_overlap=64,
    )

    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Embedding dimension: {EMBEDDING_DIMENSION}")

    # --------------------------------------------------------
    # 3. Extract PDF content using LlamaIndex
    # --------------------------------------------------------

    print("\n[2/5] Reading manufacturer PDF...")

    documents = SimpleDirectoryReader(
        input_files=[str(PDF_PATH)],
    ).load_data()

    if not documents:
        raise RuntimeError(
            "No content extracted from the PDF."
        )

    print(f"PDF pages/documents extracted: {len(documents)}")

    for document in documents:
        document.metadata["document_id"] = "grundfos_cr_manual"
        document.metadata["equipment_family"] = "pumps"
        document.metadata["manufacturer"] = "Grundfos"

    # --------------------------------------------------------
    # 4. Connect to PostgreSQL + PGVector
    # --------------------------------------------------------

    print("\n[3/5] Connecting to PGVector...")

    vector_store = PGVectorStore.from_params(
        database="maintidoc",
        host="127.0.0.1",
        port=5433,
        user="maintidoc",
        password=password,
        table_name=PG_TABLE_NAME,
        embed_dim=EMBEDDING_DIMENSION,
        use_jsonb=True,
        perform_setup=True,
    )

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store
    )

    print(f"PGVector collection: {PG_TABLE_NAME}")

    # --------------------------------------------------------
    # 5. Index complete PDF
    # --------------------------------------------------------

    print("\n[4/5] Indexing complete manufacturer PDF...")

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )

    print("\nFull PDF indexing completed successfully!")

    # --------------------------------------------------------
    # 6. Test troubleshooting retrieval
    # --------------------------------------------------------

    print("\n[5/5] Testing semantic retrieval...")

    query = (
        "Grundfos CR pump does not run: "
        "possible causes, troubleshooting and remedies"
    )

    print(f"\nQuery: {query}")

    retriever = index.as_retriever(
        similarity_top_k=5
    )

    results = retriever.retrieve(query)

    print("\n" + "=" * 60)
    print("RETRIEVAL RESULTS")
    print("=" * 60)

    for rank, result in enumerate(results, start=1):

        metadata = result.node.metadata

        print(f"\n--- RESULT #{rank} ---")

        print(f"Score: {result.score}")
        print(
            f"Source: {metadata.get('file_name', 'Unknown')}"
        )
        print(
            f"Page: {metadata.get('page_label', 'Unknown')}"
        )
        print(
            f"Equipment: {metadata.get('equipment_family', 'Unknown')}"
        )

        print("\nRetrieved text:")
        print(result.node.get_content()[:700])

    print("\n" + "=" * 60)
    print("MAINTiDOC PGVECTOR VALIDATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
