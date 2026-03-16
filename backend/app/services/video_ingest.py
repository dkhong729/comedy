from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy.orm import Session

from ..config import settings
from ..models import Child, Observation, Video
from .metrics import recompute_scores_for_date
from .tracking import (
    Detection,
    ReIDRegistry,
    TrackSample,
    TrackState,
    associate_tracks,
    clamp_bbox,
    extract_appearance_feature,
)


@dataclass
class IngestResult:
    video_id: int
    capture_date: date
    tracks: int
    children_created: int
    observations: int
    scores_updated: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "capture_date": self.capture_date,
            "tracks": self.tracks,
            "children_created": self.children_created,
            "observations": self.observations,
            "scores_updated": self.scores_updated,
        }


class PersonDetector:
    def __init__(self, backend: str = "yolo", yolo_model_path: str | None = None):
        self.backend = backend.lower()
        self.hog = None
        self.model = None
        self.yolo_tracker = settings.yolo_tracker

        if self.backend == "yolo":
            yolo_cfg_dir = settings.storage_dir / ".yolo_cfg"
            yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_cfg_dir))
            try:
                from ultralytics import YOLO  # type: ignore
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "YOLO backend requested but ultralytics is not installed. "
                    "Run: pip install -r backend/requirements.txt"
                ) from exc
            except Exception as exc:
                raise RuntimeError(f"Failed to initialize ultralytics: {exc}") from exc
            model_path = yolo_model_path or settings.yolo_model_path
            model_ref: str
            candidate = Path(model_path)
            if candidate.exists():
                model_ref = str(candidate.resolve())
            else:
                workspace_guess = Path(__file__).resolve().parents[3] / candidate
                if workspace_guess.exists():
                    model_ref = str(workspace_guess.resolve())
                else:
                    model_ref = model_path
            try:
                self.model = YOLO(model_ref)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load YOLO model '{model_path}'. "
                    "Provide a local .pt path in YOLO_MODEL_PATH or allow model download."
                ) from exc
        else:
            self.backend = "hog"
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
        if self.backend == "yolo":
            return self._detect_yolo(frame)
        return self._detect_hog(frame)

    def track(self, frame: np.ndarray) -> list[tuple[int, tuple[int, int, int, int], float]]:
        if self.backend != "yolo":
            raise RuntimeError("track() is only available when detector_backend=yolo")
        assert self.model is not None

        kwargs: dict[str, Any] = {
            "source": frame,
            "persist": True,
            "classes": [0],
            "tracker": self.yolo_tracker,
            "verbose": False,
            "conf": settings.yolo_confidence,
            "iou": settings.yolo_iou,
            "imgsz": settings.yolo_imgsz,
        }
        if settings.yolo_device:
            kwargs["device"] = settings.yolo_device

        results = self.model.track(**kwargs)
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or boxes.xyxy is None:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        if boxes.id is None:
            ids = np.full(shape=(len(xyxy),), fill_value=-1, dtype=np.int32)
        else:
            ids = boxes.id.cpu().numpy().astype(np.int32)

        tracks: list[tuple[int, tuple[int, int, int, int], float]] = []
        for track_id, box, score in zip(ids, xyxy, conf):
            x1, y1, x2, y2 = box.tolist()
            if (x2 - x1) * (y2 - y1) < 1500:
                continue
            tracks.append((int(track_id), (int(x1), int(y1), int(x2), int(y2)), float(score)))
        return tracks

    def _detect_hog(self, frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
        assert self.hog is not None
        rects, weights = self.hog.detectMultiScale(
            frame,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.03,
        )
        detections: list[tuple[tuple[int, int, int, int], float]] = []
        for rect, conf in zip(rects, weights):
            x, y, w, h = rect
            if w * h < 1500:
                continue
            detections.append(((int(x), int(y), int(x + w), int(y + h)), float(conf)))
        return detections

    def _detect_yolo(self, frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
        assert self.model is not None
        kwargs: dict[str, Any] = {
            "source": frame,
            "classes": [0],
            "verbose": False,
            "conf": settings.yolo_confidence,
            "iou": settings.yolo_iou,
            "imgsz": settings.yolo_imgsz,
        }
        if settings.yolo_device:
            kwargs["device"] = settings.yolo_device
        results = self.model.predict(**kwargs)

        detections: list[tuple[tuple[int, int, int, int], float]] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        for box, score in zip(xyxy, conf):
            x1, y1, x2, y2 = box.tolist()
            if (x2 - x1) * (y2 - y1) < 1500:
                continue
            detections.append(((int(x1), int(y1), int(x2), int(y2)), float(score)))
        return detections


def _resolve_video_path(video_path: str | Path) -> Path:
    path = Path(video_path)
    if path.exists():
        return path.resolve()

    workspace_guess = Path(__file__).resolve().parents[3] / path
    if workspace_guess.exists():
        return workspace_guess.resolve()

    mounted_guess = Path("/workspace") / path
    if mounted_guess.exists():
        return mounted_guess.resolve()

    raise FileNotFoundError(f"Video file not found: {video_path}")


def _save_snapshot(frame: np.ndarray, bbox: tuple[int, int, int, int], filename: str) -> str | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    x1 -= int(bw * settings.snapshot_expand_x)
    x2 += int(bw * settings.snapshot_expand_x)
    y1 -= int(bh * settings.snapshot_expand_top)
    y2 += int(bh * settings.snapshot_expand_bottom)
    x1, y1, x2, y2 = clamp_bbox((x1, y1, x2, y2), w, h)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    max_size = max(64, settings.snapshot_max_size)
    max_side = max(crop.shape[0], crop.shape[1])
    if max_side > max_size:
        scale = max_size / float(max_side)
        new_w = max(1, int(crop.shape[1] * scale))
        new_h = max(1, int(crop.shape[0] * scale))
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    out_path = settings.storage_dir / "snapshots" / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix or ".jpg"
    ok, encoded = cv2.imencode(ext, crop)
    if not ok:
        return None
    try:
        encoded.tofile(str(out_path))
    except Exception:
        return None
    return str(Path("snapshots") / filename).replace("\\", "/")


def _create_child(db: Session, embedding: np.ndarray) -> Child:
    child = Child(code="PENDING", embedding=embedding.tolist())
    db.add(child)
    db.flush()
    child.code = f"C{child.id:04d}"
    return child


def _collect_tracks_hog(
    cap: cv2.VideoCapture,
    detector: PersonDetector,
    fps: float,
    stride: int,
    capture_date: date,
    video_id: int,
) -> list[TrackState]:
    active_tracks: dict[int, TrackState] = {}
    finished_tracks: list[TrackState] = []
    next_track_id = 1
    max_missed_frames = max(1, int(0.8 * fps / stride))
    snapshot_interval = max(0.1, settings.snapshot_interval_sec)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride != 0:
            frame_idx += 1
            continue

        timestamp_sec = frame_idx / fps
        raw_dets = detector.detect(frame)
        detections: list[Detection] = []
        for bbox, conf in raw_dets:
            feat = extract_appearance_feature(frame, bbox)
            detections.append(Detection(bbox=bbox, confidence=conf, feature=feat))

        track_list = list(active_tracks.values())
        matches, unmatched_tracks, unmatched_dets = associate_tracks(track_list, detections, min_score=0.32)

        for track_i, det_i in matches:
            track = track_list[track_i]
            det = detections[det_i]
            sample = TrackSample(
                frame_index=frame_idx,
                timestamp_sec=timestamp_sec,
                bbox=det.bbox,
                confidence=det.confidence,
            )
            if timestamp_sec - track.last_snapshot_ts >= snapshot_interval:
                fname = f"{capture_date}_v{video_id}_t{track.local_id}_{frame_idx}.jpg"
                sample.snapshot_path = _save_snapshot(frame, det.bbox, fname)
                track.last_snapshot_ts = timestamp_sec
            track.add_sample(sample, det.feature)

        for track_i in unmatched_tracks:
            track = track_list[track_i]
            track.missed_frames += 1
            if track.missed_frames > max_missed_frames:
                finished_tracks.append(track)
                active_tracks.pop(track.local_id, None)

        for det_i in unmatched_dets:
            det = detections[det_i]
            track = TrackState(local_id=next_track_id)
            next_track_id += 1
            sample = TrackSample(
                frame_index=frame_idx,
                timestamp_sec=timestamp_sec,
                bbox=det.bbox,
                confidence=det.confidence,
            )
            if timestamp_sec - track.last_snapshot_ts >= snapshot_interval:
                fname = f"{capture_date}_v{video_id}_t{track.local_id}_{frame_idx}.jpg"
                sample.snapshot_path = _save_snapshot(frame, det.bbox, fname)
                track.last_snapshot_ts = timestamp_sec
            track.add_sample(sample, det.feature)
            active_tracks[track.local_id] = track

        frame_idx += 1

    finished_tracks.extend(active_tracks.values())
    return [track for track in finished_tracks if len(track.samples) >= settings.min_track_samples]


def _collect_tracks_yolo_bytetrack(
    cap: cv2.VideoCapture,
    detector: PersonDetector,
    fps: float,
    stride: int,
    capture_date: date,
    video_id: int,
) -> list[TrackState]:
    tracks_by_id: dict[int, TrackState] = {}
    fallback_track_id = 1_000_000
    snapshot_interval = max(0.1, settings.snapshot_interval_sec)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride != 0:
            frame_idx += 1
            continue

        timestamp_sec = frame_idx / fps
        tracked = detector.track(frame)
        for track_id, bbox, conf in tracked:
            if track_id < 0:
                track_id = fallback_track_id
                fallback_track_id += 1

            feat = extract_appearance_feature(frame, bbox)
            track = tracks_by_id.get(track_id)
            if track is None:
                track = TrackState(local_id=track_id)
                tracks_by_id[track_id] = track

            sample = TrackSample(
                frame_index=frame_idx,
                timestamp_sec=timestamp_sec,
                bbox=bbox,
                confidence=conf,
            )

            if timestamp_sec - track.last_snapshot_ts >= snapshot_interval:
                fname = f"{capture_date}_v{video_id}_t{track.local_id}_{frame_idx}.jpg"
                sample.snapshot_path = _save_snapshot(frame, bbox, fname)
                track.last_snapshot_ts = timestamp_sec

            track.add_sample(sample, feat)

        frame_idx += 1

    return [track for track in tracks_by_id.values() if len(track.samples) >= settings.min_track_samples]


def _persist_tracks(
    db: Session,
    tracks: list[TrackState],
    video_id: int,
) -> tuple[int, int]:
    registry = ReIDRegistry(threshold=settings.reid_match_threshold)
    existing_children = db.query(Child).all()
    registry.load((child.id, child.embedding) for child in existing_children)
    child_cache: dict[int, Child] = {child.id: child for child in existing_children}

    children_created = 0
    observations_written = 0

    for track in tracks:
        emb = track.embedding()
        child_id = registry.match(emb)
        if child_id is None:
            child = _create_child(db, emb)
            child_id = child.id
            children_created += 1
            child_cache[child_id] = child
            registry.upsert(child_id, emb)
        else:
            merged = registry.upsert(child_id, emb)
            child = child_cache.get(child_id)
            if child is not None:
                child.embedding = merged.tolist()

        for sample in track.samples:
            obs = Observation(
                video_id=video_id,
                child_id=child_id,
                frame_index=sample.frame_index,
                timestamp_sec=sample.timestamp_sec,
                bbox_x1=float(sample.bbox[0]),
                bbox_y1=float(sample.bbox[1]),
                bbox_x2=float(sample.bbox[2]),
                bbox_y2=float(sample.bbox[3]),
                confidence=float(sample.confidence),
                track_local_id=track.local_id,
                image_path=sample.snapshot_path,
            )
            db.add(obs)
            observations_written += 1

    return children_created, observations_written


def ingest_video(
    db: Session,
    video_path: str | Path,
    capture_date: date | None = None,
    detector_backend: str | None = None,
    frame_stride: int | None = None,
) -> IngestResult:
    source_path = _resolve_video_path(video_path)
    use_date = capture_date or datetime.now().date()
    stride = max(1, frame_stride if frame_stride is not None else settings.frame_stride)
    backend = (detector_backend or settings.detector_backend).lower()

    settings.snapshot_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {source_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video = Video(
        source_path=str(source_path),
        capture_date=use_date,
        fps=fps,
        frame_count=frame_count,
    )
    db.add(video)
    db.flush()

    detector = PersonDetector(backend=backend, yolo_model_path=settings.yolo_model_path)
    try:
        if backend == "yolo":
            tracks = _collect_tracks_yolo_bytetrack(cap, detector, fps, stride, use_date, video.id)
        else:
            tracks = _collect_tracks_hog(cap, detector, fps, stride, use_date, video.id)
    finally:
        cap.release()
    children_created, observations_written = _persist_tracks(db, tracks, video.id)

    scores_updated = recompute_scores_for_date(db, use_date)
    db.commit()

    return IngestResult(
        video_id=video.id,
        capture_date=use_date,
        tracks=len(tracks),
        children_created=children_created,
        observations=observations_written,
        scores_updated=scores_updated,
    )
