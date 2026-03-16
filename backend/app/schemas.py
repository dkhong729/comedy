from datetime import date, datetime

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    video_path: str = Field(..., description="Video absolute/relative path")
    capture_date: date | None = Field(default=None, description="If omitted use current date")
    detector_backend: str | None = Field(default=None, description="yolo (ByteTrack) or hog")
    frame_stride: int | None = Field(default=None, ge=1, le=120)


class IngestResponse(BaseModel):
    video_id: int
    capture_date: date
    tracks: int
    children_created: int
    observations: int
    scores_updated: int


class ChildSummary(BaseModel):
    id: int
    code: str
    created_at: datetime

    class Config:
        from_attributes = True


class PhotoItem(BaseModel):
    observation_id: int
    child_id: int
    child_code: str
    timestamp_sec: float
    confidence: float
    image_url: str | None
    bbox: list[float]


class DailyScoreOut(BaseModel):
    child_id: int
    child_code: str
    score_date: date
    focus: float
    stability: float
    interaction: float
    activity: float
    learning: float
    evidence: dict
