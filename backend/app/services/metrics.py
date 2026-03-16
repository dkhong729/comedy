from collections import defaultdict
from datetime import date

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..models import DailyScore, Observation, Video


def _clip_100(value: float) -> float:
    return float(max(0.0, min(100.0, value)))


def _center(obs: Observation) -> tuple[float, float]:
    return ((obs.bbox_x1 + obs.bbox_x2) / 2.0, (obs.bbox_y1 + obs.bbox_y2) / 2.0)


def recompute_scores_for_date(db: Session, score_date: date) -> int:
    stmt = (
        select(Observation, Video)
        .join(Video, Observation.video_id == Video.id)
        .where(Video.capture_date == score_date)
        .order_by(Observation.child_id, Observation.video_id, Observation.frame_index)
    )
    rows = db.execute(stmt).all()
    if not rows:
        return 0

    child_obs: dict[int, list[Observation]] = defaultdict(list)
    frame_groups: dict[tuple[int, int], list[Observation]] = defaultdict(list)
    for obs, _ in rows:
        child_obs[obs.child_id].append(obs)
        frame_groups[(obs.video_id, obs.frame_index)].append(obs)

    interaction_hits: dict[int, int] = defaultdict(int)
    appearance_frames: dict[int, int] = defaultdict(int)
    for group in frame_groups.values():
        for obs in group:
            appearance_frames[obs.child_id] += 1
            c1 = _center(obs)
            close = False
            for other in group:
                if other.child_id == obs.child_id:
                    continue
                c2 = _center(other)
                if np.linalg.norm(np.array(c1) - np.array(c2)) <= settings.interaction_distance_px:
                    close = True
                    break
            if close:
                interaction_hits[obs.child_id] += 1

    updated = 0
    for child_id, obs_list in child_obs.items():
        obs_list.sort(key=lambda x: (x.video_id, x.frame_index))

        speeds: list[float] = []
        continuity_parts: list[float] = []
        frames_by_video: dict[int, list[int]] = defaultdict(list)
        last_by_video: dict[int, Observation] = {}

        for obs in obs_list:
            frames_by_video[obs.video_id].append(obs.frame_index)
            prev = last_by_video.get(obs.video_id)
            if prev is not None:
                dt = max(1e-3, obs.timestamp_sec - prev.timestamp_sec)
                p1 = np.array(_center(prev))
                p2 = np.array(_center(obs))
                speeds.append(float(np.linalg.norm(p2 - p1) / dt))
            last_by_video[obs.video_id] = obs

        for _, frames in frames_by_video.items():
            if not frames:
                continue
            span = max(frames) - min(frames) + 1
            density = len(set(frames)) / max(1, span)
            continuity_parts.append(float(density))

        mean_speed = float(np.mean(speeds)) if speeds else 0.0
        std_speed = float(np.std(speeds)) if speeds else 0.0
        continuity = float(np.mean(continuity_parts)) if continuity_parts else 0.0
        high_motion_ratio = float(np.mean(np.array(speeds) > settings.default_focus_speed_px_s)) if speeds else 0.0

        activity = _clip_100((mean_speed / 70.0) * 100.0)
        stability = _clip_100(100.0 * (0.5 * (1.0 - min(1.0, std_speed / 80.0)) + 0.5 * continuity))
        focus = _clip_100(100.0 * (0.65 * (1.0 - high_motion_ratio) + 0.35 * continuity))

        interaction_total = appearance_frames.get(child_id, 0)
        interaction = _clip_100((interaction_hits.get(child_id, 0) / max(1, interaction_total)) * 100.0)
        activity_balance = _clip_100(100.0 - abs(activity - 55.0) * 1.5)
        learning = _clip_100(
            0.35 * focus + 0.20 * stability + 0.20 * interaction + 0.25 * activity_balance
        )

        evidence = {
            "observation_count": len(obs_list),
            "mean_speed_px_s": round(mean_speed, 3),
            "std_speed_px_s": round(std_speed, 3),
            "continuity": round(continuity, 3),
            "interaction_hits": interaction_hits.get(child_id, 0),
            "interaction_total_frames": interaction_total,
            "high_motion_ratio": round(high_motion_ratio, 3),
        }

        score = db.query(DailyScore).filter_by(child_id=child_id, score_date=score_date).one_or_none()
        if score is None:
            score = DailyScore(
                child_id=child_id,
                score_date=score_date,
                focus=round(focus, 2),
                stability=round(stability, 2),
                interaction=round(interaction, 2),
                activity=round(activity, 2),
                learning=round(learning, 2),
                evidence=evidence,
            )
            db.add(score)
        else:
            score.focus = round(focus, 2)
            score.stability = round(stability, 2)
            score.interaction = round(interaction, 2)
            score.activity = round(activity, 2)
            score.learning = round(learning, 2)
            score.evidence = evidence
        updated += 1

    db.flush()
    return updated

