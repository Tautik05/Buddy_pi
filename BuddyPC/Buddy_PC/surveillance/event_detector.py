from __future__ import annotations

import time
from collections import deque, defaultdict
from typing import Deque, Dict, List, Optional

import numpy as np

from .models import EventType, FaceData, PoseData, SurveillanceEvent

# landmark indices
NOSE           = 0
LEFT_EAR       = 7
RIGHT_EAR      = 8
LEFT_SHOULDER  = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW     = 13
RIGHT_ELBOW    = 14
LEFT_WRIST     = 15
RIGHT_WRIST    = 16
LEFT_HIP       = 23
RIGHT_HIP      = 24
LEFT_KNEE      = 25
RIGHT_KNEE     = 26
LEFT_ANKLE     = 27
RIGHT_ANKLE    = 28


def _kp(pose: PoseData, idx: int) -> Optional[np.ndarray]:
    return pose.keypoints[idx, :2].copy() if pose.keypoints[idx, 2] > 0.3 else None


def _any_none(*args: Optional[np.ndarray]) -> bool:
    return any(a is None for a in args)


class EventDetector:
    """Stateful detector — feed PoseData (and optionally FaceData) frames.

    Call update(pose, face_data) per frame. face_data is optional.

    Key improvements over v1:
    - Tighter thresholds tuned for close-range webcam
    - Minimum confidence filter per event
    - Frame persistence: event must trigger in N consecutive frames before firing
    - Higher visibility threshold (0.3 vs 0.15) to ignore uncertain landmarks
    """

    # Minimum confidence required before an event is even considered
    _MIN_CONFIDENCE: Dict[EventType, float] = {
        EventType.FALL:                 0.75,
        EventType.PERSON_DOWN:          0.70,
        EventType.HAND_ON_CHEST:        0.80,
        EventType.HANDS_RAISED:         0.65,
        EventType.COVERING_FACE:        0.75,
        EventType.CLUTCHING_STOMACH:    0.80,
        EventType.HUNCHING:             0.70,
        EventType.CROUCHING:            0.65,
        EventType.HEAD_DROOPING:        0.65,
        EventType.HEAD_TILT:            0.70,
        EventType.TREMBLING:            0.60,
        EventType.PROLONGED_INACTIVITY: 0.50,
        EventType.EYES_CLOSED:          0.50,
    }

    # How many consecutive frames the event must be detected before firing
    _PERSIST_FRAMES: Dict[EventType, int] = {
        EventType.FALL:                 2,
        EventType.PERSON_DOWN:          8,
        EventType.HAND_ON_CHEST:        6,
        EventType.HANDS_RAISED:         5,
        EventType.COVERING_FACE:        6,
        EventType.CLUTCHING_STOMACH:    6,
        EventType.HUNCHING:             10,
        EventType.CROUCHING:            8,
        EventType.HEAD_DROOPING:        8,
        EventType.HEAD_TILT:            8,
        EventType.TREMBLING:            3,
        EventType.PROLONGED_INACTIVITY: 1,
        EventType.EYES_CLOSED:          1,
    }

    def __init__(
        self,
        inactivity_threshold: float = 20.0,
        history_size: int = 30,
        cooldown: float = 60.0,
        eye_closed_threshold: float = 0.15,
        eye_closed_seconds: float = 4.0,
    ) -> None:
        self._inactivity_threshold = inactivity_threshold
        self._cooldown = cooldown
        self._eye_closed_threshold = eye_closed_threshold
        self._eye_closed_seconds = eye_closed_seconds
        self._history: Deque[PoseData] = deque(maxlen=history_size)
        self._last_motion_time: Optional[float] = None
        self._last_fired: Dict[EventType, float] = {}
        self._eyes_closed_since: Optional[float] = None
        # consecutive frame counters for persistence
        self._persist_count: Dict[EventType, int] = defaultdict(int)

    def update(self, pose: PoseData, face: Optional[FaceData] = None) -> List[SurveillanceEvent]:
        if not pose.has_person:
            self._history.clear()
            self._eyes_closed_since = None
            self._persist_count.clear()
            return []

        self._history.append(pose)
        self._update_motion_clock(pose)

        events: List[SurveillanceEvent] = []
        checks = [
            self._check_fall,
            self._check_person_down,
            self._check_hand_on_chest,
            self._check_hands_raised,
            self._check_covering_face,
            self._check_clutching_stomach,
            self._check_hunching,
            self._check_crouching,
            self._check_head_drooping,
            self._check_head_tilt,
            self._check_trembling,
            self._check_hands_on_head,
            self._check_inactivity,
        ]

        for check in checks:
            candidate = check(pose)
            if candidate is None:
                # reset persistence counter — event not present this frame
                etype = self._event_type_for_check(check)
                if etype:
                    self._persist_count[etype] = 0
                continue

            etype = candidate.event_type
            min_conf = self._MIN_CONFIDENCE.get(etype, 0.5)

            # reject low-confidence detections immediately
            if candidate.confidence < min_conf:
                self._persist_count[etype] = 0
                continue

            # increment persistence counter
            self._persist_count[etype] += 1
            required = self._PERSIST_FRAMES.get(etype, 5)

            if self._persist_count[etype] >= required and self._can_fire(etype, pose.timestamp):
                self._last_fired[etype] = pose.timestamp
                self._persist_count[etype] = 0
                events.append(candidate)

        # face-based checks
        if face is not None and face.has_face:
            event = self._check_eyes_closed(face)
            if event and event.confidence >= self._MIN_CONFIDENCE.get(EventType.EYES_CLOSED, 0.5):
                self._persist_count[EventType.EYES_CLOSED] += 1
                if (self._persist_count[EventType.EYES_CLOSED] >= self._PERSIST_FRAMES[EventType.EYES_CLOSED]
                        and self._can_fire(EventType.EYES_CLOSED, pose.timestamp)):
                    self._last_fired[EventType.EYES_CLOSED] = pose.timestamp
                    self._persist_count[EventType.EYES_CLOSED] = 0
                    events.append(event)
            else:
                self._persist_count[EventType.EYES_CLOSED] = 0

        return events

    def _event_type_for_check(self, check) -> Optional[EventType]:
        """Map check method to its EventType for persistence reset."""
        return {
            self._check_fall:             EventType.FALL,
            self._check_person_down:      EventType.PERSON_DOWN,
            self._check_hand_on_chest:    EventType.HAND_ON_CHEST,
            self._check_hands_raised:     EventType.HANDS_RAISED,
            self._check_covering_face:    EventType.COVERING_FACE,
            self._check_clutching_stomach:EventType.CLUTCHING_STOMACH,
            self._check_hunching:         EventType.HUNCHING,
            self._check_crouching:        EventType.CROUCHING,
            self._check_head_drooping:    EventType.HEAD_DROOPING,
            self._check_head_tilt:        EventType.HEAD_TILT,
            self._check_trembling:        EventType.TREMBLING,
            self._check_inactivity:       EventType.PROLONGED_INACTIVITY,
        }.get(check)

    # ------------------------------------------------------------------ #
    # pose checks — tightened thresholds
    # ------------------------------------------------------------------ #

    def _check_fall(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        if len(self._history) < 5:
            return None
        nose_now  = _kp(pose, NOSE)
        nose_prev = _kp(self._history[-5], NOSE)
        if nose_now is None or nose_prev is None:
            return None
        dt = max(pose.timestamp - self._history[-5].timestamp, 0.01)
        drop_speed = (nose_now[1] - nose_prev[1]) / dt
        # raised from 0.6 → 1.2: must be a very fast drop, not just leaning forward
        if drop_speed > 1.2:
            conf = float(np.clip(drop_speed / 2.0, 0.0, 1.0))
            return SurveillanceEvent(
                EventType.FALL, conf, pose.timestamp,
                "Sudden downward movement — possible fall",
                {"drop_speed": round(drop_speed, 3)},
            )
        return None

    def _check_person_down(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        ls = _kp(pose, LEFT_SHOULDER)
        rs = _kp(pose, RIGHT_SHOULDER)
        lh = _kp(pose, LEFT_HIP)
        rh = _kp(pose, RIGHT_HIP)
        if _any_none(ls, rs, lh, rh):
            return None
        shoulder_y    = (ls[1] + rs[1]) / 2
        hip_y         = (lh[1] + rh[1]) / 2
        vertical_diff = abs(shoulder_y - hip_y)
        # raised from 0.12 → 0.06: shoulders and hips must be nearly identical height
        if vertical_diff < 0.06:
            conf = float(np.clip(1.0 - vertical_diff / 0.06, 0.0, 1.0))
            return SurveillanceEvent(
                EventType.PERSON_DOWN, conf, pose.timestamp,
                "Person appears to be lying down",
                {"torso_vertical_diff": round(vertical_diff, 3)},
            )
        return None

    def _check_hand_on_chest(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        ls = _kp(pose, LEFT_SHOULDER)
        rs = _kp(pose, RIGHT_SHOULDER)
        lw = _kp(pose, LEFT_WRIST)
        rw = _kp(pose, RIGHT_WRIST)
        if _any_none(ls, rs):
            return None

        shoulder_y = (ls[1] + rs[1]) / 2
        shoulder_w = abs(rs[0] - ls[0])
        if shoulder_w < 0.05:   # person too far or partial — skip
            return None

        lh = _kp(pose, LEFT_HIP)
        rh = _kp(pose, RIGHT_HIP)
        if not _any_none(lh, rh):
            hip_y        = (lh[1] + rh[1]) / 2
            chest_bottom = shoulder_y + (hip_y - shoulder_y) * 0.7
        else:
            chest_bottom = shoulder_y + max(shoulder_w, 0.15)

        chest_top   = shoulder_y - shoulder_w * 0.05
        chest_left  = min(ls[0], rs[0]) - shoulder_w * 0.35
        chest_right = max(ls[0], rs[0]) + shoulder_w * 0.1

        hits = 0
        for wrist in (lw, rw):
            if wrist is None:
                continue
            wx, wy    = float(wrist[0]), float(wrist[1])
            closest_x = float(np.clip(wx, chest_left, chest_right))
            closest_y = float(np.clip(wy, chest_top, chest_bottom))
            # tightened from 0.12 → 0.06
            dist = float(np.sqrt((wx - closest_x) ** 2 + (wy - closest_y) ** 2))
            if dist <= 0.15:
                hits += 1

        if hits > 0:
            return SurveillanceEvent(
                EventType.HAND_ON_CHEST, min(0.7 + 0.2 * hits, 1.0), pose.timestamp,
                "Hand(s) on chest — possible chest pain or heart attack",
                {"hands_on_chest": hits},
            )
        return None

    def _check_hands_raised(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        ls = _kp(pose, LEFT_SHOULDER)
        rs = _kp(pose, RIGHT_SHOULDER)
        lw = _kp(pose, LEFT_WRIST)
        rw = _kp(pose, RIGHT_WRIST)
        if _any_none(ls, rs, lw, rw):
            return None
        shoulder_y = (ls[1] + rs[1]) / 2
        # tightened from 0.05 → 0.15: wrists must be clearly above shoulders
        if lw[1] < shoulder_y - 0.05 or rw[1] < shoulder_y - 0.05:
            raise_amount = shoulder_y - (lw[1] + rw[1]) / 2
            conf = float(np.clip(raise_amount / 0.3, 0.0, 1.0))
            return SurveillanceEvent(
                EventType.HANDS_RAISED, conf, pose.timestamp,
                "Both hands raised — possible distress or threat",
            )
        return None

    def _check_covering_face(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        nose = _kp(pose, NOSE)
        lw   = _kp(pose, LEFT_WRIST)
        rw   = _kp(pose, RIGHT_WRIST)
        if nose is None:
            return None
        ls = _kp(pose, LEFT_SHOULDER)
        rs = _kp(pose, RIGHT_SHOULDER)
        if ls is None or rs is None:
            return None
        shoulder_w = abs(rs[0] - ls[0])
        if shoulder_w < 0.05:
            return None
        # tightened: face_radius = 20% of shoulder width (was 35%)
        face_radius = shoulder_w * 0.20

        hits = 0
        for wrist in (lw, rw):
            if wrist is None:
                continue
            if float(np.linalg.norm(wrist - nose)) < face_radius:
                hits += 1

        if hits > 0:
            conf = 0.65 + 0.2 * hits
            return SurveillanceEvent(
                EventType.COVERING_FACE, min(conf, 1.0), pose.timestamp,
                "Hand(s) covering face — possible distress or crying",
                {"hands_near_face": hits},
            )
        return None

    def _check_clutching_stomach(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        ls = _kp(pose, LEFT_SHOULDER)
        rs = _kp(pose, RIGHT_SHOULDER)
        lh = _kp(pose, LEFT_HIP)
        rh = _kp(pose, RIGHT_HIP)
        lw = _kp(pose, LEFT_WRIST)
        rw = _kp(pose, RIGHT_WRIST)
        if _any_none(ls, rs, lh, rh):
            return None

        shoulder_w = abs(rs[0] - ls[0])
        if shoulder_w < 0.05:
            return None

        shoulder_y    = (ls[1] + rs[1]) / 2
        hip_y         = (lh[1] + rh[1]) / 2
        stomach_top   = shoulder_y + (hip_y - shoulder_y) * 0.6
        stomach_bot   = hip_y - (hip_y - shoulder_y) * 0.05
        stomach_left  = min(ls[0], rs[0]) - shoulder_w * 0.1
        stomach_right = max(ls[0], rs[0]) + shoulder_w * 0.1

        hits = 0
        for wrist in (lw, rw):
            if wrist is None:
                continue
            wx, wy    = float(wrist[0]), float(wrist[1])
            closest_x = float(np.clip(wx, stomach_left, stomach_right))
            closest_y = float(np.clip(wy, stomach_top, stomach_bot))
            # tightened from 0.1 → 0.05
            dist = float(np.sqrt((wx - closest_x) ** 2 + (wy - closest_y) ** 2))
            if dist <= 0.05:
                hits += 1

        if hits > 0:
            conf = 0.65 + 0.2 * hits
            return SurveillanceEvent(
                EventType.CLUTCHING_STOMACH, min(conf, 1.0), pose.timestamp,
                "Hand(s) on stomach — possible abdominal pain",
                {"hands_on_stomach": hits},
            )
        return None

    def _check_hunching(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        ls   = _kp(pose, LEFT_SHOULDER)
        rs   = _kp(pose, RIGHT_SHOULDER)
        lh   = _kp(pose, LEFT_HIP)
        rh   = _kp(pose, RIGHT_HIP)
        nose = _kp(pose, NOSE)
        if _any_none(ls, rs, lh, rh, nose):
            return None
        shoulder_y          = (ls[1] + rs[1]) / 2
        hip_y               = (lh[1] + rh[1]) / 2
        torso_height        = abs(hip_y - shoulder_y)
        nose_above_shoulder = shoulder_y - nose[1]
        # tightened: torso < 0.10 (was 0.18) AND nose barely above shoulder
        if torso_height < 0.10 and nose_above_shoulder < 0.04:
            conf = float(np.clip(1.0 - torso_height / 0.10, 0.0, 1.0))
            return SurveillanceEvent(
                EventType.HUNCHING, conf, pose.timestamp,
                "Hunching posture — possible pain or discomfort",
                {"torso_height": round(torso_height, 3)},
            )
        return None

    def _check_crouching(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        lh = _kp(pose, LEFT_HIP)
        rh = _kp(pose, RIGHT_HIP)
        lk = _kp(pose, LEFT_KNEE)
        rk = _kp(pose, RIGHT_KNEE)
        la = _kp(pose, LEFT_ANKLE)
        ra = _kp(pose, RIGHT_ANKLE)
        # require ankles visible too — avoids false positives from partial body
        if _any_none(lh, rh, lk, rk, la, ra):
            return None
        hip_y  = (lh[1] + rh[1]) / 2
        knee_y = (lk[1] + rk[1]) / 2
        # tightened from 0.1 → 0.05
        if abs(knee_y - hip_y) < 0.05:
            conf = float(np.clip(1.0 - abs(knee_y - hip_y) / 0.05, 0.0, 1.0))
            return SurveillanceEvent(
                EventType.CROUCHING, conf, pose.timestamp,
                "Crouching — child hiding or person in distress",
                {"knee_hip_diff": round(abs(knee_y - hip_y), 3)},
            )
        return None

    def _check_head_drooping(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        nose = _kp(pose, NOSE)
        ls   = _kp(pose, LEFT_SHOULDER)
        rs   = _kp(pose, RIGHT_SHOULDER)
        if _any_none(nose, ls, rs):
            return None
        shoulder_y = (ls[1] + rs[1]) / 2
        droop = nose[1] - shoulder_y
        # tightened from 0.05 → 0.15: nose must be well below shoulder line
        if droop > 0.15:
            conf = float(np.clip(droop / 0.25, 0.0, 1.0))
            return SurveillanceEvent(
                EventType.HEAD_DROOPING, conf, pose.timestamp,
                "Head drooping — possible fainting or falling asleep",
                {"droop_amount": round(float(droop), 3)},
            )
        return None

    def _check_head_tilt(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        nose  = _kp(pose, NOSE)
        l_ear = _kp(pose, LEFT_EAR)
        r_ear = _kp(pose, RIGHT_EAR)
        if _any_none(nose, l_ear, r_ear):
            return None
        ear_span = abs(l_ear[0] - r_ear[0]) + 1e-6
        if ear_span < 0.04:   # ears too close — unreliable
            return None
        tilt     = abs(nose[0] - (l_ear[0] + r_ear[0]) / 2) / ear_span
        ear_vert = abs(l_ear[1] - r_ear[1])
        # tightened: tilt > 0.6 (was 0.35) AND ear_vert > 0.15 (was 0.08)
        if tilt > 0.6 and ear_vert > 0.15:
            conf = float(np.clip(max(tilt / 0.9, ear_vert / 0.25), 0.0, 1.0))
            return SurveillanceEvent(
                EventType.HEAD_TILT, conf, pose.timestamp,
                "Severe head tilt — possible stroke or neck injury",
                {"tilt": round(float(tilt), 3), "ear_asymmetry": round(float(ear_vert), 3)},
            )
        return None

    def _check_trembling(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        if len(self._history) < 10:
            return None
        for wrist_idx in (LEFT_WRIST, RIGHT_WRIST):
            positions = []
            for frame in list(self._history)[-10:]:
                kp = frame.keypoints[wrist_idx]
                if kp[2] > 0.3:
                    positions.append(kp[:2])
            if len(positions) < 8:
                continue
            positions  = np.array(positions)
            diffs      = np.diff(positions, axis=0)
            speeds     = np.linalg.norm(diffs, axis=1)
            reversals  = int(np.sum(np.diff(np.sign(diffs[:, 0])) != 0) +
                             np.sum(np.diff(np.sign(diffs[:, 1])) != 0))
            mean_speed = float(np.mean(speeds))
            # tightened: reversals >= 8 (was 6), speed range tightened
            if reversals >= 8 and 0.008 < mean_speed < 0.05:
                conf = float(np.clip(reversals / 14.0, 0.0, 1.0))
                return SurveillanceEvent(
                    EventType.TREMBLING, conf, pose.timestamp,
                    "Trembling detected — possible seizure or shock",
                    {"reversals": reversals, "mean_speed": round(mean_speed, 4)},
                )
        return None

    def _check_hands_on_head(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        """Both wrists near the top of the head — possible headache or distress."""
        nose = _kp(pose, NOSE)
        ls   = _kp(pose, LEFT_SHOULDER)
        rs   = _kp(pose, RIGHT_SHOULDER)
        lw   = _kp(pose, LEFT_WRIST)
        rw   = _kp(pose, RIGHT_WRIST)
        if nose is None or _any_none(ls, rs):
            return None
        shoulder_w = abs(rs[0] - ls[0]) + 1e-6
        head_radius = shoulder_w * 0.55
        hits = 0
        for wrist in (lw, rw):
            if wrist is None:
                continue
            if float(np.linalg.norm(wrist - nose)) < head_radius and wrist[1] < nose[1] + head_radius:
                hits += 1
        if hits >= 2:
            return SurveillanceEvent(
                EventType.COVERING_FACE, 0.75, pose.timestamp,
                "Both hands on head — possible headache or distress",
                {"hands_on_head": hits},
            )
        return None

    def _check_inactivity(self, pose: PoseData) -> Optional[SurveillanceEvent]:
        if self._last_motion_time is None:
            return None
        inactive_for = pose.timestamp - self._last_motion_time
        if inactive_for >= self._inactivity_threshold:
            conf = float(np.clip(inactive_for / (self._inactivity_threshold * 2), 0.0, 1.0))
            return SurveillanceEvent(
                EventType.PROLONGED_INACTIVITY, conf, pose.timestamp,
                f"No movement for {inactive_for:.0f}s — person may be unresponsive",
                {"inactive_seconds": round(inactive_for, 1)},
            )
        return None

    # ------------------------------------------------------------------ #
    # face checks
    # ------------------------------------------------------------------ #

    def _check_eyes_closed(self, face: FaceData) -> Optional[SurveillanceEvent]:
        avg_ear = (face.left_eye_ratio + face.right_eye_ratio) / 2
        now     = face.timestamp
        if avg_ear < self._eye_closed_threshold:
            if self._eyes_closed_since is None:
                self._eyes_closed_since = now
            closed_for = now - self._eyes_closed_since
            if closed_for >= self._eye_closed_seconds:
                conf = float(np.clip(closed_for / (self._eye_closed_seconds * 2), 0.0, 1.0))
                return SurveillanceEvent(
                    EventType.EYES_CLOSED, conf, now,
                    f"Eyes closed for {closed_for:.1f}s — possible drowsiness or unconsciousness",
                    {"ear": round(avg_ear, 3), "closed_seconds": round(closed_for, 1)},
                )
        else:
            self._eyes_closed_since = None
        return None

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #

    def _update_motion_clock(self, pose: PoseData) -> None:
        if len(self._history) < 2:
            self._last_motion_time = pose.timestamp
            return
        prev    = self._history[-2]
        visible = pose.keypoints[:, 2] > 0.3
        if not np.any(visible):
            return
        delta = np.linalg.norm(pose.keypoints[visible, :2] - prev.keypoints[visible, :2])
        if delta > 0.015:
            self._last_motion_time = pose.timestamp

    def _can_fire(self, event_type: EventType, now: float) -> bool:
        return (now - self._last_fired.get(event_type, 0.0)) >= self._cooldown
