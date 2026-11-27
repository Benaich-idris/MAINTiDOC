
"""
MAINTiDOC — Dynamic Indexing API

Run:
poetry run uvicorn backend.api.index_main:app \
    --host 127.0.0.1 --port 8000
"""

import logging
import re

from threading import Lock

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from backend.api.upload_main import app

from backend.ingestion.dynamic_multimodal_indexer import (
    index_uploaded_document,
)


logger = logging.getLogger("maintidoc.index_api")

router = APIRouter(
    prefix="/documents",
    tags=["Dynamic PDF Documents"],
)

index_lock = Lock()

DOCUMENT_ID_PATTERN = re.compile(r"^[a-f0-9]{64}$")


def run_indexing(document_id):

    # Only one indexing job at a time to avoid
    # competing for limited GPU memory.
    with index_lock:
        return index_uploaded_document(document_id)


@router.post(
    "/{document_id}/index",
    summary="Index an uploaded PDF with BGE-M3 and CLIP",
)
async def index_document(document_id: str):

    if not DOCUMENT_ID_PATTERN.fullmatch(document_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid document ID.",
        )

    try:

        result = await run_in_threadpool(
            run_indexing,
            document_id,
        )

        return result

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Uploaded document not found.",
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    except Exception:

        logger.exception(
            "Document indexing failed."
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Indexing failed. Check server logs "
                "and document metadata."
            ),
        )


app.include_router(router)
