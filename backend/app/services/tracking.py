from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable

import cv2
import numpy as np

BBox = tuple[int, int, int, int]
FEATURE_DIM = 276


@dataclass
class Detection:
    bbox: BBox
    confidence: float
    feature: np.ndarray


@dataclass
class TrackSample:
    frame_index: int
    timestamp_sec: float
    bbox: BBox
    confidence: float
    snapshot_path: str | None = None


@dataclass
class TrackState:
    local_id: int
    samples: list[TrackSample] = field(default_factory=list)
    feature_bank: list[np.ndarray] = field(default_factory=list)
    last_bbox: BBox | None = None
    last_frame_index: int = -1
    missed_frames: int = 0
    last_snapshot_ts: float = -1e9

    def add_sample(self, sample: TrackSample, feature: np.ndarray) -> None:
        self.samples.append(sample)
        self.feature_bank.append(feature)
        self.last_bbox = sample.bbox
        self.last_frame_index = sample.frame_index
        self.missed_frames = 0

    def embedding(self) -> np.ndarray:
        if not self.feature_bank:
            return np.zeros(FEATURE_DIM, dtype=np.float32)
        stacked = np.vstack(self.feature_bank)
        mean_vec = stacked.mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm < 1e-8:
            return mean_vec.astype(np.float32)
        return (mean_vec / norm).astype(np.float32)


def clamp_bbox(bbox: BBox, width: int, height: int) -> BBox:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return (x1, y1, x2, y2)


def compute_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
    a_area = float((ax2 - ax1) * (ay2 - ay1))
    b_area = float((bx2 - bx1) * (by2 - by1))
    return inter_area / max(1e-8, (a_area + b_area - inter_area))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


@lru_cache(maxsize=1)
def _face_cascade() -> cv2.CascadeClassifier:
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def _hsv_hist(img: np.ndarray, bins_h: int, bins_s: int) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [bins_h, bins_s], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten().astype(np.float32)


def extract_appearance_feature(frame: np.ndarray, bbox: BBox) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(bbox, w, h)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    upper = crop[: max(1, crop.shape[0] // 2), :]
    cloth_hist = _hsv_hist(upper, bins_h=12, bins_s=12)  # 144
    body_hist = _hsv_hist(crop, bins_h=8, bins_s=8)  # 64

    box_w = float(max(1, x2 - x1))
    box_h = float(max(1, y2 - y1))
    aspect = box_w / box_h
    area_ratio = (box_w * box_h) / max(1.0, float(w * h))
    center_x = ((x1 + x2) / 2.0) / max(1.0, float(w))

    face_hist = np.zeros(64, dtype=np.float32)
    face_present = 0.0
    try:
        cascade = _face_cascade()
        if not cascade.empty():
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                face_crop = crop[fy : fy + fh, fx : fx + fw]
                if face_crop.size > 0:
                    face_hist = _hsv_hist(face_crop, bins_h=8, bins_s=8)
                    face_present = 1.0
    except Exception:
        face_hist = np.zeros(64, dtype=np.float32)
        face_present = 0.0

    geometry = np.array([aspect, area_ratio, center_x, face_present], dtype=np.float32)
    feat = np.concatenate([cloth_hist, body_hist, face_hist, geometry]).astype(np.float32)
    norm = np.linalg.norm(feat)
    if norm < 1e-8:
        return feat
    return feat / norm


def association_score(track: TrackState, detection: Detection) -> float:
    if track.last_bbox is None:
        return 0.0
    iou = compute_iou(track.last_bbox, detection.bbox)
    app = cosine_similarity(track.embedding(), detection.feature)
    return 0.45 * iou + 0.55 * app


def associate_tracks(
    tracks: list[TrackState],
    detections: list[Detection],
    min_score: float = 0.35,
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    candidates: list[tuple[float, int, int]] = []
    for ti, track in enumerate(tracks):
        for di, det in enumerate(detections):
            score = association_score(track, det)
            if score >= min_score:
                candidates.append((score, ti, di))

    candidates.sort(key=lambda x: x[0], reverse=True)
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()
    matches: list[tuple[int, int]] = []

    for _, ti, di in candidates:
        if ti in matched_tracks or di in matched_dets:
            continue
        matched_tracks.add(ti)
        matched_dets.add(di)
        matches.append((ti, di))

    unmatched_tracks = set(range(len(tracks))) - matched_tracks
    unmatched_dets = set(range(len(detections))) - matched_dets
    return matches, unmatched_tracks, unmatched_dets


class ReIDRegistry:
    def __init__(self, threshold: float = 0.88):
        self.threshold = threshold
        self._embeddings: dict[int, np.ndarray] = {}

    def load(self, rows: Iterable[tuple[int, list[float] | None]]) -> None:
        for child_id, emb in rows:
            if not emb:
                continue
            vec = np.array(emb, dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm < 1e-8:
                continue
            self._embeddings[child_id] = vec / norm

    def match(self, embedding: np.ndarray) -> int | None:
        best_id: int | None = None
        best_score = -1.0
        for child_id, vec in self._embeddings.items():
            score = cosine_similarity(vec, embedding)
            if score > best_score:
                best_score = score
                best_id = child_id
        if best_id is not None and best_score >= self.threshold:
            return best_id
        return None

    def upsert(self, child_id: int, embedding: np.ndarray, momentum: float = 0.25) -> np.ndarray:
        old = self._embeddings.get(child_id)
        if old is None:
            self._embeddings[child_id] = embedding
            return embedding
        merged = (1.0 - momentum) * old + momentum * embedding
        norm = np.linalg.norm(merged)
        if norm > 1e-8:
            merged = merged / norm
        self._embeddings[child_id] = merged
        return merged
