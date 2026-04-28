from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from backend.models.schemas import DocumentResponse
from backend.core.rag import rag_pipeline
import logging

router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    doc_type: str = Form(default="policy"),
):
    filename = file.filename or "unknown"
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    try:
        raw = await file.read()
        if suffix == ".pdf":
            content = _extract_pdf_text(raw)
        else:
            content = raw.decode("utf-8", errors="ignore")

        if not content.strip():
            raise HTTPException(status_code=400, detail="File appears to be empty")

        chunks_added = rag_pipeline.add_document(content, filename, doc_type)
        return DocumentResponse(
            message="Document indexed successfully",
            chunks_added=chunks_added,
            filename=filename,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Document upload error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def _extract_pdf_text(raw: bytes) -> str:
    try:
        import pypdf
        import io

        reader = pypdf.PdfReader(io.BytesIO(raw))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        raise HTTPException(status_code=500, detail="pypdf not installed. Run: pip install pypdf")


@router.get("/count")
async def document_count():
    return {"count": rag_pipeline.document_count()}
