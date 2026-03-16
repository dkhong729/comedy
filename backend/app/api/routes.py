from datetime import date
import io

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Child, DailyScore, Observation, Video
from ..schemas import ChildSummary, DailyScoreOut, IngestRequest, IngestResponse, PhotoItem
from ..services.video_ingest import ingest_video

router = APIRouter(prefix="/api", tags=["kids-vision"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/line/entry")
def line_entry(request: Request) -> dict[str, str]:
    base = str(request.base_url).rstrip("/")
    return {"url": f"{base}/line"}


@router.get("/line/qr")
def line_qr(request: Request) -> Response:
    try:
        import qrcode
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail="qrcode package is not installed") from exc

    base = str(request.base_url).rstrip("/")
    target = f"{base}/line"

    image = qrcode.make(target)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")


@router.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest, db: Session = Depends(get_db)) -> IngestResponse:
    try:
        result = ingest_video(
            db,
            req.video_path,
            capture_date=req.capture_date,
            detector_backend=req.detector_backend,
            frame_stride=req.frame_stride,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IngestResponse(**result.to_dict())


@router.get("/children", response_model=list[ChildSummary])
def list_children(db: Session = Depends(get_db)) -> list[ChildSummary]:
    rows = db.query(Child).order_by(Child.id.asc()).all()
    return rows


@router.get("/children/by-code/{code}", response_model=ChildSummary)
def get_child_by_code(code: str, db: Session = Depends(get_db)) -> ChildSummary:
    child = db.query(Child).filter(Child.code == code.upper()).one_or_none()
    if child is None:
        raise HTTPException(status_code=404, detail=f"Child code not found: {code}")
    return child


@router.get("/children/{child_id}/photos", response_model=list[PhotoItem])
def get_child_photos(
    child_id: int,
    score_date: date = Query(..., description="YYYY-MM-DD"),
    db: Session = Depends(get_db),
) -> list[PhotoItem]:
    child = db.query(Child).filter(Child.id == child_id).one_or_none()
    if child is None:
        raise HTTPException(status_code=404, detail=f"Child id not found: {child_id}")

    rows = (
        db.query(Observation)
        .join(Video, Observation.video_id == Video.id)
        .filter(Observation.child_id == child_id, Video.capture_date == score_date)
        .order_by(Observation.timestamp_sec.asc())
        .all()
    )

    items: list[PhotoItem] = []
    for row in rows:
        image_url = f"/media/{row.image_path}" if row.image_path else None
        items.append(
            PhotoItem(
                observation_id=row.id,
                child_id=child.id,
                child_code=child.code,
                timestamp_sec=row.timestamp_sec,
                confidence=row.confidence,
                image_url=image_url,
                bbox=[row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2],
            )
        )
    return items


@router.get("/children/{child_id}/scores", response_model=DailyScoreOut)
def get_child_scores(
    child_id: int,
    score_date: date = Query(..., description="YYYY-MM-DD"),
    db: Session = Depends(get_db),
) -> DailyScoreOut:
    child = db.query(Child).filter(Child.id == child_id).one_or_none()
    if child is None:
        raise HTTPException(status_code=404, detail=f"Child id not found: {child_id}")

    row = db.query(DailyScore).filter(DailyScore.child_id == child_id, DailyScore.score_date == score_date).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"No score data for {child.code} on {score_date}")

    return DailyScoreOut(
        child_id=child.id,
        child_code=child.code,
        score_date=row.score_date,
        focus=row.focus,
        stability=row.stability,
        interaction=row.interaction,
        activity=row.activity,
        learning=row.learning,
        evidence=row.evidence,
    )
