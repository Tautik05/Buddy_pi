from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np

from .models import FaceData, PoseData

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_POSE_MODEL  = str(_HERE / "pose_landmarker.task")
_FACE_MODEL  = str(_HERE / "face_landmarker.task")

# Face Mesh eye landmark indices (same as before — FaceLandmarker uses 478 landmarks)
_L_EYE_TOP, _L_EYE_BOT, _L_EYE_L, _L_EYE_R = 159, 145, 33, 133
_R_EYE_TOP, _R_EYE_BOT, _R_EYE_L, _R_EYE_R = 386, 374, 362, 263

BaseOptions        = mp.tasks.BaseOptions
PoseLandmarker     = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOpts = mp.tasks.vision.PoseLandmarkerOptions
FaceLandmarker     = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOpts = mp.tasks.vision.FaceLandmarkerOptions
RunningMode        = mp.tasks.vision.RunningMode
VisionRunningMode  = mp.tasks.vision.RunningMode


class PoseEngine:
    """Extract MediaPipe pose + face landmarks from any BGR frame.

    Uses the mediapipe 0.10+ Tasks API (PoseLandmarker / FaceLandmarker).
    Completely camera-agnostic — pass any numpy frame to process().
    """

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        # model_complexity 0=lite, 1=full, 2=heavy — map to task files
        # We only ship lite; fall back gracefully
        pose_model = _POSE_MODEL
        face_model = _FACE_MODEL

        if not Path(pose_model).exists():
            raise FileNotFoundError(
                f"Pose model not found: {pose_model}\n"
                "Download it with:\n"
                "  curl -L -o surveillance/pose_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
            )
        if not Path(face_model).exists():
            raise FileNotFoundError(
                f"Face model not found: {face_model}\n"
                "Download it with:\n"
                "  curl -L -o surveillance/face_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/latest/face_landmarker.task"
            )

        self._pose = PoseLandmarker.create_from_options(
            PoseLandmarkerOpts(
                base_options=BaseOptions(model_asset_path=pose_model),
                running_mode=VisionRunningMode.IMAGE,
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
                num_poses=1,
            )
        )

        self._face = FaceLandmarker.create_from_options(
            FaceLandmarkerOpts(
                base_options=BaseOptions(model_asset_path=face_model),
                running_mode=VisionRunningMode.IMAGE,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
                num_faces=1,
            )
        )

    def _to_mp_image(self, frame: np.ndarray) -> mp.Image:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    def process(self, frame: np.ndarray) -> PoseData:
        """Run pose estimation on a BGR frame and return normalised PoseData."""
        height, width = frame.shape[:2]
        mp_image = self._to_mp_image(frame)
        result = self._pose.detect(mp_image)

        keypoints = np.zeros((33, 3), dtype=np.float32)
        has_person = False

        if result.pose_landmarks:
            has_person = True
            for i, lm in enumerate(result.pose_landmarks[0]):
                x, y = lm.x, lm.y
                vis = lm.visibility if lm.visibility is not None else 1.0
                if x < 0 or x > 1 or y < 0 or y > 1:
                    vis = 0.0
                keypoints[i] = [
                    float(np.clip(x, 0.0, 1.0)),
                    float(np.clip(y, 0.0, 1.0)),
                    float(vis),
                ]

        return PoseData(
            timestamp=time.time(),
            keypoints=keypoints,
            frame_size=(width, height),
            has_person=has_person,
        )

    def process_face(self, frame: np.ndarray) -> FaceData:
        """Run FaceLandmarker on a BGR frame and return eye openness ratios."""
        mp_image = self._to_mp_image(frame)
        result = self._face.detect(mp_image)

        if not result.face_landmarks:
            return FaceData(
                timestamp=time.time(),
                left_eye_ratio=1.0,
                right_eye_ratio=1.0,
                has_face=False,
            )

        lm = result.face_landmarks[0]
        left_ratio  = self._eye_ratio(lm, _L_EYE_TOP, _L_EYE_BOT, _L_EYE_L, _L_EYE_R)
        right_ratio = self._eye_ratio(lm, _R_EYE_TOP, _R_EYE_BOT, _R_EYE_L, _R_EYE_R)

        return FaceData(
            timestamp=time.time(),
            left_eye_ratio=left_ratio,
            right_eye_ratio=right_ratio,
            has_face=True,
        )

    @staticmethod
    def _eye_ratio(lm: Any, top: int, bot: int, left: int, right: int) -> float:
        vert  = abs(lm[top].y - lm[bot].y)
        horiz = abs(lm[left].x - lm[right].x)
        return float(vert / (horiz + 1e-6))

    def draw(self, frame: np.ndarray, pose_data: PoseData) -> np.ndarray:
        """Draw skeleton overlay using raw keypoints (no re-inference needed)."""
        if not pose_data.has_person:
            return frame
        output = frame.copy()
        h, w = frame.shape[:2]
        # draw joints
        for i in range(33):
            x, y, vis = pose_data.keypoints[i]
            if vis > 0.15:
                cx, cy = int(x * w), int(y * h)
                cv2.circle(output, (cx, cy), 4, (0, 255, 0), -1)
        return output

    def close(self) -> None:
        self._pose.close()
        self._face.close()

    def __enter__(self) -> PoseEngine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
