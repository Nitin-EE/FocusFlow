import json
import time
import cv2
from src.detector import MultimodalDetector
from src.alerts import AlertManager
from src.analytics import SessionLogger


def load_config(path="config.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    cfg = load_config()
    detector = MultimodalDetector(models_dir="models", phone_confidence=cfg["phone_confidence"])
    alerts = AlertManager(cooldown_sec=cfg["alert_cooldown_sec"])
    logger = SessionLogger(log_dir="logs")

    cam = cv2.VideoCapture(0)
    phone_start = None
    sleep_start = None

    print("[FocusFlow] Engine running. Press 'ESC' to stop and generate your session report.")

    try:
        while cam.isOpened():
            ok, frame = cam.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            now = time.time()
            res = detector.process_frame(frame)

            # Draw phone bounding boxes
            for p in res["phones"]:
                x, y, w, h = p["bbox"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
                cv2.putText(frame, f"PHONE ({p['score']*100:.0f}%)", (x, max(25, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Draw facial/iris anchors
            for pt in res["face_points"]:
                cv2.circle(frame, pt, 3, (255, 255, 0), -1)

            # State machine priority: Phone > Drowsy > Writing Notes > Focused > Away
            state = "FOCUSED"
            banner_text = "STATUS: DEEP FOCUS"
            banner_color = (0, 255, 0)

            if res["phones"]:
                sleep_start = None
                if phone_start is None:
                    phone_start = now
                elapsed = now - phone_start
                if elapsed >= cfg["phone_hold_delay_sec"]:
                    state = "PHONE_DISTRACTION"
                    banner_text = "PHONE DETECTED! BACK TO STUDYING!"
                    banner_color = (0, 0, 255)
                    alerts.trigger_voice(cfg["messages"]["phone"], now)
                else:
                    banner_text = f"PHONE SPOTTED ({elapsed:.1f}s)..."
                    banner_color = (0, 165, 255)
            else:
                phone_start = None
                if res["pitch_ratio"] is None:
                    sleep_start = None
                    state = "AWAY"
                    banner_text = "STATUS: AWAY FROM DESK"
                    banner_color = (180, 180, 180)
                elif res["blink_score"] >= cfg["blink_cutoff"]:
                    if sleep_start is None:
                        sleep_start = now
                    elapsed = now - sleep_start
                    if elapsed >= cfg["sleep_delay_sec"]:
                        state = "DROWSY"
                        banner_text = f"WAKE UP! EYES CLOSED ({elapsed:.1f}s)"
                        banner_color = (0, 0, 255)
                        alerts.trigger_beep()
                    else:
                        banner_text = f"EYES CLOSED: {elapsed:.1f}s / {cfg['sleep_delay_sec']:.0f}s"
                        banner_color = (0, 255, 255)
                else:
                    sleep_start = None
                    if res["pitch_ratio"] > cfg["pitch_threshold"]:
                        state = "WRITING_NOTES"
                        banner_text = "STATUS: WRITING NOTES"
                        banner_color = (255, 200, 0)

            logger.log_state(state)
            cv2.putText(frame, banner_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, banner_color, 3)
            cv2.imshow("FocusFlow Telemetry Engine", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()
        logger.export_report()


if __name__ == "__main__":
    main()

