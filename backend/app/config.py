from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:55432/kids_vision"
    storage_dir: Path = BASE_DIR / "storage"
    snapshot_dir: Path = BASE_DIR / "storage" / "snapshots"

    detector_backend: str = "yolo"
    yolo_model_path: str = "yolo11n.pt"
    yolo_tracker: str = "bytetrack.yaml"
    yolo_confidence: float = 0.30
    yolo_iou: float = 0.50
    yolo_imgsz: int = 960
    yolo_device: str | None = None
    frame_stride: int = 8
    min_track_samples: int = 10
    snapshot_interval_sec: float = 0.5
    snapshot_expand_x: float = 0.30
    snapshot_expand_top: float = 0.45
    snapshot_expand_bottom: float = 0.25
    snapshot_max_size: int = 320
    reid_match_threshold: float = 0.82
    interaction_distance_px: float = 140.0
    default_focus_speed_px_s: float = 55.0


settings = Settings()
