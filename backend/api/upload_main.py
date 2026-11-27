
"""
MAINTiDOC — Dynamic PDF Upload: Step 78.1

Run:
poetry run uvicorn backend.api.upload_main:app \
    --host 127.0.0.1 --port 8000

This step validates and saves PDFs.
Multimodal indexing is implemented in Step 78.2.
"""

import hashlib
import json
import logging
import re

from pathlib import Path

import pymupdf

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel


# Preserve all existing agent and image endpoints.
from backend.api.agent_main import app


logger = logging.getLogger("maintidoc.upload")

BASE_DIR = Path(__file__).resolve().parents[2]

UPLOAD_ROOT = (
    BASE_DIR / "data" / "processed" / "uploads"
)

MAX_FILE_SIZE = 25 * 1024 * 1024
MAX_PAGES = 200

DOCUMENT_ID_PATTERN = re.compile(
    r"^[a-f0-9]{64}$"
)

router = APIRouter(
    prefix="/documents",
    tags=["Dynamic PDF Documents"],
)


class DocumentInfo(BaseModel):
    document_id: str
    file_name: str
    page_count: int
    size_bytes: int
    has_extractable_text: bool
    embedded_image_references: int
    status: str
    indexed: bool


def metadata_path(document_id: str) -> Path:
    return (
        UPLOAD_ROOT
        / document_id
        / "metadata.json"
    )


def inspect_and_save_pdf(
    data: bytes,
    original_filename: str,
) -> dict:

    if not data.startswith(b"%PDF-"):
        raise ValueError(
            "The uploaded file is not a valid PDF header."
        )

    document_id = hashlib.sha256(
        data
    ).hexdigest()

    try:
        with pymupdf.open(
            stream=data,
            filetype="pdf",
        ) as pdf:

            if pdf.is_encrypted:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

            pages = pdf.page_count

            if not 1 <= pages <= MAX_PAGES:
                raise ValueError(
                    f"PDF must contain 1–{MAX_PAGES} pages."
                )

            has_text = False
            image_references = 0

            for page in pdf:

                if not has_text and page.get_text().strip():
                    has_text = True

                image_references += len(
                    page.get_images(full=True)
                )

    except ValueError:
        raise

    except Exception as error:
        logger.warning(
            "Invalid PDF received: %s",
            type(error).__name__,
        )
        raise ValueError(
            "The PDF could not be parsed."
        ) from error

    # A hash-based directory prevents filename collisions
    # and avoids using user-provided paths.
    document_dir = UPLOAD_ROOT / document_id
    document_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    safe_name = Path(
        original_filename.replace("\\", "/")
    ).name

    safe_name = safe_name[:150] or "document.pdf"

    pdf_path = document_dir / "document.pdf"
    info_path = document_dir / "metadata.json"

    metadata = {
        "document_id": document_id,
        "file_name": safe_name,
        "page_count": pages,
        "size_bytes": len(data),
        "has_extractable_text": has_text,
        "embedded_image_references": image_references,
        "status": "uploaded_not_indexed",
        "indexed": False,
    }

    # Re-uploading the exact same PDF reuses its ID.
    # Don't overwrite future indexing metadata.
    if not pdf_path.exists():
        pdf_path.write_bytes(data)

    if info_path.exists():
        metadata = json.loads(
            info_path.read_text(encoding="utf-8")
        )
    else:
        info_path.write_text(
            json.dumps(
                metadata,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    return metadata


@router.post(
    "/upload",
    response_model=DocumentInfo,
    summary="Upload and validate a maintenance PDF",
)
async def upload_document(
    file: UploadFile = File(...),
):

    try:
        filename = file.filename or "document.pdf"

        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=415,
                detail="Only PDF files are supported.",
            )

        if file.content_type not in (
            "application/pdf",
            "application/octet-stream",
        ):
            raise HTTPException(
                status_code=415,
                detail="Unsupported upload content type.",
            )

        # Read only one byte beyond the accepted size.
        data = await file.read(MAX_FILE_SIZE + 1)

        if len(data) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="PDF exceeds the 25 MB limit.",
            )

        if not data:
            raise HTTPException(
                status_code=400,
                detail="The uploaded PDF is empty.",
            )

        try:
            metadata = await run_in_threadpool(
                inspect_and_save_pdf,
                data,
                filename,
            )

        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail=str(error),
            ) from error

        return DocumentInfo(**metadata)

    finally:
        await file.close()


@router.get(
    "/{document_id}",
    response_model=DocumentInfo,
    summary="Retrieve uploaded document metadata",
)
async def get_document(document_id: str):

    if not DOCUMENT_ID_PATTERN.fullmatch(document_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid document identifier.",
        )

    path = metadata_path(document_id)

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    try:
        metadata = json.loads(
            path.read_text(encoding="utf-8")
        )
        return DocumentInfo(**metadata)

    except (OSError, ValueError):
        logger.exception(
            "Document metadata could not be read."
        )
        raise HTTPException(
            status_code=500,
            detail="Document metadata unavailable.",
        )


app.include_router(router)
