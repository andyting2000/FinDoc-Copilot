import re
import shutil
from pathlib import Path

from app.core.config import settings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def store_uploaded_pdf(owner_user_id: str, document_id: str, file_bytes: bytes) -> Path:
    path = get_uploaded_pdf_path(owner_user_id, document_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(file_bytes)
    return path


def load_uploaded_pdf(owner_user_id: str, document_id: str) -> bytes:
    return get_uploaded_pdf_path(owner_user_id, document_id).read_bytes()


def delete_uploaded_pdf(owner_user_id: str, document_id: str) -> None:
    path = get_uploaded_pdf_path(owner_user_id, document_id)
    path.unlink(missing_ok=True)
    _remove_empty_directory(path.parent)


def delete_uploaded_pdfs_by_owner(owner_user_id: str) -> None:
    owner_directory = _owner_directory(owner_user_id)
    if owner_directory.exists():
        shutil.rmtree(owner_directory)


def get_uploaded_pdf_path(owner_user_id: str, document_id: str) -> Path:
    document_segment = _safe_segment(document_id, "document_id")
    return _owner_directory(owner_user_id) / f"{document_segment}.pdf"


def _owner_directory(owner_user_id: str) -> Path:
    owner_segment = _safe_segment(owner_user_id, "owner_user_id")
    return _storage_root() / owner_segment


def _storage_root() -> Path:
    configured = Path(settings.PDF_UPLOAD_STORAGE_PATH).expanduser()
    root = configured if configured.is_absolute() else PROJECT_ROOT / configured
    return root.resolve()


def _safe_segment(value: str, field_name: str) -> str:
    segment = str(value).strip()
    if not segment or not SAFE_SEGMENT_RE.fullmatch(segment):
        raise ValueError(f"{field_name} contains unsupported path characters.")
    return segment


def _remove_empty_directory(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass
