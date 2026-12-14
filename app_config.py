"""Centralized application configuration loaded safely from environment variables.

Never logs, serializes, or displays API credentials in UI or output logs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: str | None, default: int) -> int:
    try:
        return int(value) if value is not None and value.strip() != "" else default
    except ValueError:
        return default


def _as_float(value: str | None, default: float) -> float:
    try:
        return float(value) if value is not None and value.strip() != "" else default
    except ValueError:
        return default


def _resolve_path(raw: str | None, default_rel: str) -> Path:
    target = Path(raw.strip()) if raw and raw.strip() else Path(default_rel)
    if not target.is_absolute():
        target = BASE_DIR / target
    return target


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration snapshot for the clinical prototype."""

    app_title: str = "GenAI for Medical Imaging, Report Generation, and Clinical Decision Support System"
    app_short_title: str = "MedGenAI Clinical CDS"
    academic_disclaimer: str = (
        "ACADEMIC PROTOTYPE DISCLAIMER: This system is an academic B.Tech research prototype "
        "and is NOT a clinically validated or regulatory-cleared diagnostic device. "
        "All AI-generated imaging outputs, structured reports, and clinical decision support "
        "responses require independent interpretation and review by a qualified healthcare professional."
    )

    # Provider settings
    llm_provider: str = os.getenv("LLM_PROVIDER", "local_demo").strip().lower() or "local_demo"
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip() or "https://api.openai.com/v1"
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    hf_local_model: str = os.getenv("HF_LOCAL_MODEL", "google/flan-t5-base").strip() or "google/flan-t5-base"

    # Medical Imaging Model settings
    vision_model_mode: str = os.getenv("VISION_MODEL_MODE", "binary_v2").strip().lower() or "binary_v2"
    binary_model_dir: Path = _resolve_path(os.getenv("BINARY_MODEL_DIR"), "models/weights/binary_v2")
    binary_checkpoint_name: str = (
        os.getenv("BINARY_CHECKPOINT_NAME", "indiana_densenet121_binary_v2.pt").strip()
        or "indiana_densenet121_binary_v2.pt"
    )
    xrv_model_weights: str = os.getenv("XRV_MODEL_WEIGHTS", "densenet121-res224-all").strip() or "densenet121-res224-all"
    xrv_cache_dir: Path = _resolve_path(os.getenv("XRV_CACHE_DIR"), "models/weights")
    xrv_finding_threshold: float = _as_float(os.getenv("XRV_FINDING_THRESHOLD"), 0.50)
    auto_download_model_weights: bool = _as_bool(os.getenv("AUTO_DOWNLOAD_MODEL_WEIGHTS"), False)

    # RAG & Vector Store settings
    embedding_model: str = (
        os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
        or "sentence-transformers/all-MiniLM-L6-v2"
    )
    rag_chunk_size: int = _as_int(os.getenv("RAG_CHUNK_SIZE"), 650)
    rag_chunk_overlap: int = _as_int(os.getenv("RAG_CHUNK_OVERLAP"), 100)
    rag_top_k: int = _as_int(os.getenv("RAG_TOP_K"), 4)
    rag_min_relevance_score: float = _as_float(os.getenv("RAG_MIN_RELEVANCE_SCORE"), 0.30)

    # Paths
    data_dir: Path = BASE_DIR / "data"
    sqlite_db_path: Path = field(default_factory=lambda: _resolve_path(os.getenv("SQLITE_DB_PATH"), "data/medical_genai.db"))
    faiss_index_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("FAISS_INDEX_DIR"), "data/faiss_index"))
    knowledge_base_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("KNOWLEDGE_BASE_DIR"), "data/knowledge_base"))
    upload_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("UPLOAD_DIR"), "data/uploads"))
    report_export_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("REPORT_EXPORT_DIR"), "data/exports"))
    sample_images_dir: Path = BASE_DIR / "data" / "sample_images"
    evaluation_dir: Path = BASE_DIR / "data" / "evaluation"
    evaluation_results_dir: Path = BASE_DIR / "evaluation" / "results"

    # Image validation limits
    allowed_image_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg")
    min_image_width: int = 128
    min_image_height: int = 128
    max_image_width: int = 8192
    max_image_height: int = 8192
    max_upload_bytes: int = 25 * 1024 * 1024

    def get_secret_api_key(self, provider: str | None = None) -> str:
        """Read API key directly from env on demand without storing it on config."""
        target = (provider or self.llm_provider).strip().lower()
        if target == "gemini":
            return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if target == "openai_compatible":
            return (os.getenv("OPENAI_API_KEY") or "").strip()
        return ""

    def has_api_key(self, provider: str | None = None) -> bool:
        return bool(self.get_secret_api_key(provider))

    def ensure_directories(self) -> None:
        for directory in (
            self.data_dir,
            self.xrv_cache_dir,
            self.binary_model_dir,
            self.sqlite_db_path.parent,
            self.faiss_index_dir,
            self.knowledge_base_dir,
            self.upload_dir,
            self.report_export_dir,
            self.sample_images_dir,
            self.evaluation_dir,
            self.evaluation_results_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_config() -> AppConfig:
    """Return an initialized AppConfig and ensure required directories exist."""
    cfg = AppConfig()
    cfg.ensure_directories()
    return cfg
