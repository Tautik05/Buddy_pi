"""
Surveillance test — webcam live feed.

Run from Buddy_PC/:
    python test_surveillance.py

Press Q to quit.
"""

import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from surveillance import EventDetector, EventType, PoseEngine

# color per event severity
_EVENT_COLORS = {
    EventType.FALL:                  (0, 0, 255),
    EventType.HAND_ON_CHEST:         (0, 0, 255),
    EventType.PERSON_DOWN:           (0, 0, 255),
    EventType.EYES_CLOSED:           (0, 0, 255),
    EventType.HEAD_DROOPING:         (0, 0, 200),
    EventType.TREMBLING:             (0, 0, 200),
    EventType.HEAD_TILT:             (0, 0, 200),
    EventType.HANDS_RAISED:          (0, 165, 255),
    EventType.PROLONGED_INACTIVITY:  (0, 165, 255),
    EventType.COVERING_FACE:         (0, 165, 255),
    EventType.CLUTCHING_STOMACH:     (0, 200, 255),
    EventType.HUNCHING:              (0, 255, 255),
    EventType.CROUCHING:             (0, 255, 255),
}

_ALERT_DURATION = 3.0   # seconds to keep alert on screen


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam")
        sys.exit(1)

    engine   = PoseEngine(model_complexity=1)
    detector = EventDetector(inactivity_threshold=10.0, cooldown=5.0)

    active_alerts: list[tuple[str, tuple[int, int, int], float]] = []  # (text, color, expire_time)

    print("Surveillance running — press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pose_data = engine.process(frame)
        face_data = engine.process_face(frame)
        events    = detector.update(pose_data, face_data)
        display   = engine.draw(frame, pose_data)

        now = time.time()

        for event in events:
            color = _EVENT_COLORS.get(event.event_type, (255, 255, 255))
            text  = f"[{event.event_type.value.upper()}] {event.description} ({event.confidence:.0%})"
            active_alerts.append((text, color, now + _ALERT_DURATION))
            print(f"EVENT: {text}")

        # remove expired alerts
        active_alerts = [(t, c, e) for t, c, e in active_alerts if e > now]

        # draw alerts on frame
        for i, (text, color, _) in enumerate(active_alerts):
            y = 30 + i * 30
            cv2.rectangle(display, (0, y - 20), (display.shape[1], y + 8), (0, 0, 0), -1)
            cv2.putText(display, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # status bar
        status = "Person detected" if pose_data.has_person else "No person"
        cv2.putText(display, status, (10, display.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Buddy Surveillance", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    engine.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
