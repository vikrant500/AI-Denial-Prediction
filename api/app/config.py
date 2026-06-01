"""Runtime configuration. Override via env vars (e.g. DENIAL_DB_URL=...)."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DENIAL_", case_sensitive=False)

    db_url: str = f"sqlite:///{ROOT / 'denial.db'}"
    model_path: Path = ROOT / "ml" / "artifacts" / "model.joblib"
    encoders_path: Path = ROOT / "ml" / "artifacts" / "encoders.joblib"
    feature_names_path: Path = ROOT / "ml" / "artifacts" / "feature_names.json"
    cms_features_path: Path = ROOT / "ml" / "artifacts" / "cms_diagnosis_features.csv"
    dataset5_path: Path = ROOT / "data" / "Dataset5_Final_Healthcare_Claims_Dataset.csv"

    seed_on_startup: bool = True
    seed_sample_size: int | None = None  # None = load all 50k rows

    cors_origins: list[str] = [
        "http://localhost:5173",  # vite default
        "http://localhost:3000",
    ]


settings = Settings()
