import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URLS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "efficientdet_lite0.tflite": "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
}


class MultimodalDetector:
    def __init__(self, models_dir="models", phone_confidence=0.40):
        os.makedirs(models_dir, exist_ok=True)
        face_model_path = self._ensure_model(models_dir, "face_landmarker.task")
        obj_model_path = self._ensure_model(models_dir, "efficientdet_lite0.tflite")

        face_options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=face_model_path),
            output_face_blendshapes=True,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.face_detector = vision.FaceLandmarker.create_from_options(face_options)

        obj_options = vision.ObjectDetectorOptions(
            base_options=python.BaseOptions(model_asset_path=obj_model_path),
            score_threshold=phone_confidence,
            max_results=3,
            category_allowlist=["cell phone"],
        )
        self.phone_detector = vision.ObjectDetector.create_from_options(obj_options)

    def _ensure_model(self, models_dir, filename):
        path = os.path.join(models_dir, filename)
        if not os.path.exists(path):
            print(f"[FocusFlow] Downloading {filename}...")
            urllib.request.urlretrieve(MODEL_URLS[filename], path)
        return path

    def process_frame(self, bgr_frame):
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        face_res = self.face_detector.detect(mp_image)
        obj_res = self.phone_detector.detect(mp_image)

        phones = []
        for det in obj_res.detections:
            bbox = det.bounding_box
            phones.append({
                "bbox": (int(bbox.origin_x), int(bbox.origin_y), int(bbox.width), int(bbox.height)),
                "score": float(det.categories[0].score),
            })

        pitch_ratio = None
        blink_score = 0.0
        face_points = []

        if face_res.face_landmarks and face_res.face_blendshapes:
            lms = face_res.face_landmarks[0]
            forehead_y, nose_y, chin_y = lms[10].y, lms[1].y, lms[152].y
            pitch_ratio = (nose_y - forehead_y) / ((chin_y - forehead_y) + 1e-5)

            blendshapes = {b.category_name: b.score for b in face_res.face_blendshapes[0]}
            blink_score = (blendshapes.get("eyeBlinkLeft", 0.0) + blendshapes.get("eyeBlinkRight", 0.0)) / 2.0

            h, w, _ = bgr_frame.shape
            for idx in (10, 1, 152, 468, 473):
                face_points.append((int(lms[idx].x * w), int(lms[idx].y * h)))

        return {
            "phones": phones,
            "pitch_ratio": pitch_ratio,
            "blink_score": blink_score,
            "face_points": face_points,
        }