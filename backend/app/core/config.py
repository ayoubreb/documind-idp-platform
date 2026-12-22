from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = "development"
    database_url: str = "sqlite:///./documind_local.db"

    @field_validator("database_url", mode="before")
    @classmethod
    def _fallback_sqlite_when_empty(cls, val: object) -> str:
        if val is None or not str(val).strip():
            return "sqlite:///./documind_local.db"
        return str(val).strip()

    jwt_secret_key: str = "documind_dev_secret_key_change_in_production_32b"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60
    cors_allow_origins: str = "http://localhost:8501"
    login_rate_limit_per_minute: int = 10
    login_rate_limit_window_seconds: int = 60
    admin_initial_password: str = ""
    analyst_initial_password: str = ""
    auditor_initial_password: str = ""
    n8n_initial_password: str = ""

    llm_backend: str = "ollama"  # gemini | ollama | regex
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    ollama_vlm_model: str = "qwen2.5vl:7b"
    ollama_timeout_seconds: float = 25.0
    vlm_enabled: bool = True

    embedding_backend: str = "ollama"  # gemini | ollama | tfidf_svd
    gemini_embedding_model: str = "text-embedding-004"
    ollama_embedding_model: str = "nomic-embed-text"
    semantic_dup_threshold: float = 0.94

    ocr_engine: str = "tesseract"  # paddle | tesseract
    stp_threshold: float = 0.85
    max_upload_mb: int = 15
    upload_dir: str = "./uploads"
    model_dir: str = "./models_registry"
    auto_retrain_every_n_hitl: int = 5
    frontend_base_url: str = "http://localhost:8501"
    auto_seed_on_startup: bool = True


settings = Settings()
