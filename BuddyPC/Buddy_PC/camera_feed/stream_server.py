"""
PC Camera Stream Server
Captures from Zebronics webcam and streams MJPEG over HTTP to the Raspberry Pi.
Run this on your PC: python stream_server.py
Access on Pi at: http://10.56.91.62:5000/video
"""

import threading
import cv2
from flask import Flask, Response
import mdns_broadcaster

PC_HOST = "0.0.0.0"
PC_PORT = 5000

app = Flask(__name__)


def find_camera():
    """Try camera indices 0-5 and return the first one that works."""
    for idx in range(6):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)  # CAP_DSHOW avoids MSMF errors on Windows
        if not cap.isOpened():
            cap.release()
            continue
        ok, _ = cap.read()
        if ok:
            print(f"[Camera Server] Found camera at index {idx}")
            return cap
        cap.release()
    return None


camera = find_camera()
if camera is None:
    print("[Camera Server] ERROR: No camera found. Make sure the Zebronics camera is plugged in.")
    raise SystemExit(1)


def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            continue
        _, buffer = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")


@app.route("/video")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/")
def index():
    return "<h3>Camera stream running. Go to <a href='/video'>/video</a></h3>"


def show_preview():
    """Show local OpenCV preview window for debugging."""
    print("[Camera Server] Preview window open. Press 'q' to quit.")
    while True:
        success, frame = camera.read()
        if not success:
            continue
        cv2.imshow("Zebronics Camera - Debug Preview", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    mdns_broadcaster.start(service_name="buddypc", port=PC_PORT)
    import atexit; atexit.register(mdns_broadcaster.stop)
    threading.Thread(target=lambda: app.run(host=PC_HOST, port=PC_PORT, threaded=True), daemon=True).start()
    print(f"[Camera Server] Streaming on http://buddypc.local:{PC_PORT}/video")
    show_preview()
