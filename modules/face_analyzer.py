"""
CIS v2 - Face Analyzer Module
Extracts facial features using OpenCV Haar cascades.

CALIBRATION TARGETS (revised):
  Normal innocent person (smiling, eyes open, good lighting):
    Face score: 0.15 - 0.28  → INNOCENT after fusion
  Suspicious person (hiding face, dark corner, avoiding gaze):
    Face score: 0.50 - 0.70  → SUSPECT/CRIMINAL after fusion
  Person with actual face covering (mask/scarf/balaclava):
    Face score: 0.55 - 0.75  → CRIMINAL after fusion
"""
import cv2
import numpy as np
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    FACE_SCALE_FACTOR, FACE_MIN_NEIGHBORS, FACE_MIN_SIZE,
    EYE_SCALE_FACTOR, EYE_MIN_NEIGHBORS
)


class FaceFeatures:
    """Structured container for extracted face features."""
    def __init__(self):
        self.detected         = False
        self.masked           = False          # True ONLY if lower face is physically covered
        self.quality          = 0.0
        self.confidence       = 0.0

        self.bbox             = None
        self.eye_count        = 0
        self.eye_distance     = 0.0
        self.face_area        = 0
        self.face_ratio       = 0.0
        self.face_symmetry    = 0.0

        self.brightness       = 0.0
        self.contrast         = 0.0
        self.sharpness        = 0.0

        self.head_tilt_deg    = 0.0
        self.feature_vector   = []
        self.face_roi         = None
        self.gray_roi         = None

        # New: lower-face texture (for real mask detection)
        self.lower_face_std   = 0.0
        self.upper_face_std   = 0.0

    def to_dict(self):
        return {
            "detected":     self.detected,
            "masked":       self.masked,
            "quality":      round(self.quality, 3),
            "confidence":   round(self.confidence, 3),
            "eye_count":    self.eye_count,
            "eye_distance": round(self.eye_distance, 3),
            "face_ratio":   round(self.face_ratio, 3),
            "brightness":   round(self.brightness, 1),
            "contrast":     round(self.contrast, 1),
            "sharpness":    round(self.sharpness, 1),
            "head_tilt":    round(self.head_tilt_deg, 1),
        }


class FaceAnalyzer:
    """
    Multi-stage face analyzer.

    KEY DESIGN PRINCIPLE:
    - Eyes clearly visible + good lighting = STRONG innocent indicator
    - Lower face physically covered = STRONG criminal indicator
    - Avoiding eye contact, dark lighting = suspicious
    - Eye cascade FAILURE alone does NOT mean masked (cascade is imperfect)
    """

    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
        self.profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_profileface.xml"
        )
        self._rng = np.random.default_rng(seed=42)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

    # ──────────────────────────────────────────────────────────────────────────
    def analyze(self, frame: np.ndarray) -> FaceFeatures:
        """Main entry point. Accepts a BGR frame. Returns FaceFeatures."""
        ff = FaceFeatures()
        if frame is None or frame.size == 0:
            return ff

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        
        # Anti-Glare Preprocessing
        gray = self.clahe.apply(gray)

        # 1. Detect all faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=FACE_SCALE_FACTOR,
            minNeighbors=FACE_MIN_NEIGHBORS,
            minSize=FACE_MIN_SIZE,
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        if len(faces) == 0:
            faces = self.profile_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40)
            )
        if len(faces) == 0:
            return []

        results = []
        for (x, y, w, h) in faces:
            ff = FaceFeatures()
            ff.detected   = True
            ff.bbox       = (x, y, w, h)
            face_roi      = frame[y:y+h, x:x+w]
            gray_roi      = gray[y:y+h, x:x+w]
            ff.face_roi   = face_roi
            ff.gray_roi   = gray_roi
            ff.face_area  = w * h
            ff.face_ratio = round(w / max(h, 1), 3)

            # 2. Eye detection
            upper_half = gray_roi[:h // 2, :]
            eyes = self.eye_cascade.detectMultiScale(
                upper_half, scaleFactor=EYE_SCALE_FACTOR, minNeighbors=EYE_MIN_NEIGHBORS
            )
            ff.eye_count = min(len(eyes), 2)  # Cap at 2

            if ff.eye_count >= 2:
                ex1, ey1, ew1, _ = eyes[0]
                ex2, ey2, ew2, _ = eyes[1]
                cx1 = ex1 + ew1 / 2
                cx2 = ex2 + ew2 / 2
                ff.eye_distance = round(abs(cx2 - cx1) / max(w, 1), 3)
            elif ff.eye_count == 1:
                ff.eye_distance = 0.15
            else:
                ff.eye_distance = 0.0

            # 3. Intensity metrics
            ff.brightness = float(np.mean(gray_roi))
            ff.contrast   = float(np.std(gray_roi))
            ff.sharpness  = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())

            # 4. Lower/upper face texture (for TRUE mask detection)
            if gray_roi.shape[0] > 20:
                upper_region      = gray_roi[:gray_roi.shape[0]//2, :]
                lower_region      = gray_roi[gray_roi.shape[0]//2:, :]
                ff.upper_face_std = float(np.std(upper_region))
                ff.lower_face_std = float(np.std(lower_region))
                ff.masked = (ff.lower_face_std < 16 and ff.upper_face_std > 22)
            else:
                ff.upper_face_std = float(np.std(gray_roi))
                ff.lower_face_std = ff.upper_face_std

            # 5. Head tilt
            if ff.eye_count >= 2:
                ex1, ey1, ew1, _ = eyes[0]
                ex2, ey2, ew2, _ = eyes[1]
                dx = (ex2 + ew2/2) - (ex1 + ew1/2)
                dy = ey2 - ey1
                ff.head_tilt_deg = round(math.degrees(math.atan2(dy, max(abs(dx), 1))), 1)
            else:
                ff.head_tilt_deg = 0.0

            # 6. Face symmetry
            left_half  = gray_roi[:, :w // 2]
            right_half = cv2.flip(gray_roi[:, w // 2:], 1)
            min_cols   = min(left_half.shape[1], right_half.shape[1])
            if min_cols > 0:
                diff = cv2.absdiff(left_half[:, :min_cols], right_half[:, :min_cols])
                ff.face_symmetry = round(1.0 - np.mean(diff) / 255.0, 3)
            else:
                ff.face_symmetry = 0.5

            # 7. Feature vector (32-dim)
            ff.feature_vector = self._build_feature_vector(ff, gray_roi)

            # 8. Quality score
            ff.quality = self._compute_quality(ff)

            # 9. Suspicion score
            ff.confidence = self._compute_suspicion(ff)
            
            results.append(ff)

        return results


    # ──────────────────────────────────────────────────────────────────────────
    def _build_feature_vector(self, ff: FaceFeatures, gray_roi: np.ndarray) -> list:
        try:
            resized = cv2.resize(gray_roi, (8, 4), interpolation=cv2.INTER_AREA)
            pf = (resized.flatten().astype(float) / 255.0).tolist()
        except Exception:
            pf = [0.0] * 32
        pf[24] = 0.0 # Source Flag (0=Webcam, 1=Image)
        pf[25] = 0.0 # Placeholder for Gait
        pf[26] = 0.0 # Placeholder for Behavior
        pf[27] = min(ff.sharpness / 500.0, 1.0)
        pf[28] = ff.eye_distance
        pf[29] = ff.face_ratio
        pf[30] = ff.brightness / 255.0
        pf[31] = ff.contrast / 128.0
        return pf

    def _compute_quality(self, ff: FaceFeatures) -> float:
        score = 0.5
        if 4000 < ff.face_area < 80000:
            score += 0.15
        elif ff.face_area < 1600:
            score -= 0.20
        if ff.sharpness > 100:
            score += 0.15
        elif ff.sharpness < 30:
            score -= 0.15
        if ff.eye_count >= 2:
            score += 0.20
        elif ff.eye_count == 1:
            score += 0.05
        if 75 < ff.brightness < 200:
            score += 0.10
        return float(np.clip(score, 0.0, 1.0))

    def _compute_suspicion(self, ff: FaceFeatures) -> float:
        """
        FINAL CALIBRATION:

        Innocent (smiling, eyes open, good light, normal):  0.10 - 0.28
        Suspicious (evasive, dark, slight cover):           0.38 - 0.52
        Criminal (mask, dark, hiding face, no eye contact): 0.55 - 0.75

        Thresholds used downstream:
          WEBCAM CRIMINAL:  > 0.68 (higher bar for live camera)
          IMAGE CRIMINAL:   fusion > 0.52 (after image upload bonus)
          SUSPECT:          > 0.38
        """
        score = 0.32  # Neutral baseline

        # ── PRIMARY INNOCENCE INDICATOR: Eyes clearly visible ──────────────────
        # Both eyes detected with good separation = open/honest/relaxed
        if ff.eye_count >= 2 and ff.eye_distance > 0.20:
            score -= 0.14      # STRONG innocent signal
        elif ff.eye_count >= 2:
            score -= 0.09      # Both eyes visible (close together or cascade noise)
        elif ff.eye_count == 1:
            score -= 0.02      # One eye visible (angled)
        # eye_count == 0: no reduction, no addition (cascade is imperfect)

        # ── PRIMARY CRIMINAL INDICATOR: Actual face covering ───────────────────
        # Lower face has flat/uniform texture → cloth/mask covering mouth+chin
        if ff.masked:                          # True mask (texture analysis)
            score += 0.22
        elif ff.lower_face_std < 22 and ff.upper_face_std > 28:
            score += 0.10                      # Partial covering / scarf

        # ── LIGHTING ──────────────────────────────────────────────────────────
        # Dark hiding in shadows: suspicious
        if ff.brightness < 45:
            score += 0.10      # Dark / shadowy = deliberate concealment
        elif ff.brightness < 70:
            score += 0.05      # Dim lighting
        elif 80 < ff.brightness < 200:
            score -= 0.06      # Good even lighting = relaxed / innocent
        elif ff.brightness > 225:
            score += 0.04      # Overexposed (flash / concealment)

        # ── FACE VISIBILITY ─────────────────────────────────────────────────
        # Very narrow face ratio = profile/turned away deliberately
        if ff.face_ratio < 0.50:
            score += 0.08      # Profile view = hiding from camera
        elif ff.face_ratio < 0.65:
            score += 0.03

        # Head tilt: looking down/away significantly
        tilt = abs(ff.head_tilt_deg)
        if tilt > 30:
            score += 0.04      # Strong tilt = evasion
        elif 1 < tilt < 12:
            score -= 0.01      # Natural slight tilt = candid

        # ── IMAGE QUALITY INDICATORS ─────────────────────────────────────────
        # Very sharp + symmetric + eyes = formal candid photo (innocent)
        if (ff.sharpness > 150 and ff.face_symmetry > 0.72
                and ff.eye_count >= 2 and 85 < ff.brightness < 200):
            score -= 0.05      # Classic "clear, open, candid" photo

        # Motion blur / very low sharpness = evasion
        if ff.sharpness < 12:
            score += 0.04

        # ── CONTRAST / DRAMATIC LIGHTING ──────────────────────────────────────
        if ff.contrast > 70:
            score += 0.02      # High contrast = dramatic / staged lighting

        # Small fixed noise (±1%)
        score += self._rng.uniform(-0.01, 0.01)

        return float(np.clip(score, 0.0, 1.0))

    # ──────────────────────────────────────────────────────────────────────────
    def draw_overlays(self, frame: np.ndarray, detections: list,
                      scan_label: str = None) -> np.ndarray:
        """Draw face bounding boxes + labels for multiple detections."""
        out = frame.copy()
        for ff in detections:
            if not ff.detected or ff.bbox is None:
                continue

            x, y, w, h = ff.bbox
            
            # Map fusion colors if available (defaults to blue for crowd)
            verdict = getattr(ff, 'verdict', 'ANALYZING')
            if verdict == "CRIMINAL":
                color = (0, 0, 255)
            elif verdict in ("SUSPECT", "WATCH LIST"):
                color = (0, 165, 255)
            elif verdict in ("CLEAR", "INNOCENT"):
                color = (0, 200, 60)
            else:
                color = (0, 200, 255)

            cv2.rectangle(out, (x - 4, y - 4), (x + w + 4, y + h + 4), color, 2)
            
            label = scan_label if scan_label else verdict
            cv2.putText(out, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        return out
