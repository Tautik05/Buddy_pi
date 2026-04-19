from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class EventType(Enum):
    FALL                 = "fall"
    HAND_ON_CHEST        = "hand_on_chest"          # possible heart attack / chest pain
    HANDS_RAISED         = "hands_raised"            # distress / threat
    PROLONGED_INACTIVITY = "prolonged_inactivity"   # elderly / child unresponsive
    HUNCHING             = "hunching"                # pain / discomfort
    CROUCHING            = "crouching"               # child hiding / person in distress
    PERSON_DOWN          = "person_down"             # lying on floor
    EYES_CLOSED          = "eyes_closed"             # drowsiness / unconscious
    HEAD_DROOPING        = "head_drooping"           # fainting / falling asleep
    COVERING_FACE        = "covering_face"           # distress / crying
    CLUTCHING_STOMACH    = "clutching_stomach"       # abdominal pain
    HEAD_TILT            = "head_tilt"               # possible stroke
    TREMBLING            = "trembling"               # seizure / shock


@dataclass
class PoseData:
    """Normalized MediaPipe landmarks for one frame."""
    timestamp: float
    keypoints: np.ndarray          # shape (33, 3) — x, y, visibility (all normalized 0-1)
    frame_size: tuple[int, int]    # (width, height)
    has_person: bool


@dataclass
class FaceData:
    """Eye openness and face landmarks from MediaPipe Face Mesh."""
    timestamp: float
    left_eye_ratio: float    # 0.0 = closed, 1.0 = fully open
    right_eye_ratio: float
    has_face: bool


@dataclass
class SurveillanceEvent:
    event_type: EventType
    confidence: float              # 0.0 – 1.0
    timestamp: float
    description: str
    extra: dict = field(default_factory=dict)
