"""RTX 3060 GPU AI Engine: RTMW3D (133 WholeBody 3D Keypoints) + MediaPipe 52 ARKit Face Blendshapes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple
import urllib.request

import cv2
import numpy as np

from app.skeleton_def import ARKIT_BLENDSHAPES, WB


FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def preload_cuda_runtime() -> Tuple[str, list]:
    """Load PyTorch CUDA DLLs before ONNX Runtime CUDA 13 DLLs to prevent Windows cuDNN ABI collisions."""
    # CRITICAL on Windows: PyTorch (cu126) bundles its own cudnn_cnn64_9.dll / cudnn64_9.dll.
    # If onnxruntime.preload_dlls() loads CUDA 13's cudnn64_9.dll first, importing torch later
    # fails with OSError [WinError 127] on torch/lib/cudnn_cnn64_9.dll. Importing torch first
    # lets both PyTorch CUDA (GVHMR) and ONNX Runtime CUDA (RTMW3D-x) coexist cleanly.
    try:
        import torch  # noqa: F401
    except Exception:
        pass

    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    providers = ort.get_available_providers()
    device = "cuda" if "CUDAExecutionProvider" in providers else "cpu"
    return device, providers


@dataclass
class FrameAIResult:
    wb_3d: np.ndarray            # (133, 3) float32 RTMW3D root-relative 3D
    wb_2d: np.ndarray            # (133, 2) float32 image pixel coordinates (1920x1080)
    wb_scores: np.ndarray        # (133,) float32 confidence scores
    person_found: bool
    face_blendshapes: np.ndarray  # (52,) float32 ARKit blendshape weights [0..1]
    face_valid: bool


class WholeBodyAIEngine:
    """GPU-accelerated WholeBody 3D + 52 ARKit Facial Blendshape inference engine."""

    def __init__(self, models_dir: Path, prefer_cuda: bool = True):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.prefer_cuda = prefer_cuda

        self.device = "cpu"
        self.providers: list = []
        self._wb3d = None
        self._wb3d_live = None
        self._face_landmarker = None
        self._face_init_attempted = False
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    def initialize(
        self,
        enable_face: bool = True,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        if status_cb:
            status_cb("Initializing ONNX Runtime GPU (CUDA)...")
        det_device, self.providers = preload_cuda_runtime()
        self.device = "cuda" if (self.prefer_cuda and det_device == "cuda") else "cpu"

        if self._wb3d is None:
            if status_cb:
                status_cb(f"Loading RTMW3D-x WholeBody 3D on {self.device.upper()}...")
            from rtmlib import Wholebody3d

            self._wb3d = Wholebody3d(
                to_openpose=False,
                mode="balanced",
                backend="onnxruntime",
                device=self.device,
            )
            self._last_bbox: Optional[List[float]] = None
            self._live_frame_counter = 0

        if enable_face and not self._face_init_attempted:
            self._init_face_landmarker(status_cb)

        self._ready = True
        if status_cb:
            status_cb(f"AI Engine Ready ({self.device.upper()})")

    def _init_face_landmarker(self, status_cb: Optional[Callable[[str], None]] = None) -> None:
        self._face_init_attempted = True
        model_path = self.models_dir / "face_landmarker.task"
        if not model_path.exists():
            try:
                if status_cb:
                    status_cb("Downloading MediaPipe FaceLandmarker (52 ARKit blendshapes)...")
                urllib.request.urlretrieve(FACE_MODEL_URL, str(model_path))
            except Exception as exc:
                if status_cb:
                    status_cb(f"Face model download skipped ({exc}); using landmark fallback.")
                return

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
                min_face_detection_confidence=0.35,
                min_face_presence_confidence=0.35,
                min_tracking_confidence=0.35,
            )
            self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            if status_cb:
                status_cb(f"MediaPipe FaceLandmarker unavailable ({exc}); using landmark fallback.")
            self._face_landmarker = None

    @staticmethod
    def _select_person(
        kpts_3d: np.ndarray,
        scores: np.ndarray,
        kpts_2d: np.ndarray,
        target_hint_2d: Optional[np.ndarray] = None,
    ) -> int:
        n = len(kpts_2d)
        if n == 1:
            return 0
        if target_hint_2d is not None and np.all(np.isfinite(target_hint_2d)) and target_hint_2d[0] > 0:
            # Pick person closest to Kinect SpineBase/Torso 2D projection
            best_i = 0
            best_d = 1e18
            for i in range(n):
                hips = 0.5 * (kpts_2d[i, WB["l_hip"]] + kpts_2d[i, WB["r_hip"]])
                d = float(np.linalg.norm(hips - target_hint_2d))
                if d < best_d:
                    best_d = d
                    best_i = i
            return best_i
        # Fallback: largest + highest confidence person near image center
        best_i = 0
        best_score = -1e18
        for i in range(n):
            body_sc = float(np.mean(scores[i, :17]))
            xs = kpts_2d[i, :17, 0]
            ys = kpts_2d[i, :17, 1]
            area = float((xs.max() - xs.min()) * (ys.max() - ys.min()))
            s = body_sc * 1000.0 + area * 0.001
            if s > best_score:
                best_score = s
                best_i = i
        return best_i

    def infer_frame(
        self,
        bgr_frame: np.ndarray,
        live_mode: bool = False,
        run_face: bool = True,
        target_hint_2d: Optional[np.ndarray] = None,
        kinect_bbox_xyxy: Optional[List[float]] = None,
    ) -> FrameAIResult:
        if not self._ready:
            self.initialize(enable_face=run_face)

        empty = FrameAIResult(
            wb_3d=np.zeros((133, 3), dtype=np.float32),
            wb_2d=np.zeros((133, 2), dtype=np.float32),
            wb_scores=np.zeros((133,), dtype=np.float32),
            person_found=False,
            face_blendshapes=np.zeros((len(ARKIT_BLENDSHAPES),), dtype=np.float32),
            face_valid=False,
        )

        try:
            self._live_frame_counter = getattr(self, "_live_frame_counter", 0) + 1
            last_bbox = getattr(self, "_last_bbox", None)

            # Fast path: use Kinect body bbox or tracked previous bbox to skip YOLOX overhead!
            use_bbox = None
            if kinect_bbox_xyxy is not None:
                use_bbox = kinect_bbox_xyxy
            elif live_mode and last_bbox is not None and (self._live_frame_counter % 8 != 0):
                use_bbox = last_bbox

            if use_bbox is not None:
                kpts_3d, scores, _simcc, kpts_2d = self._wb3d.pose_model(bgr_frame, bboxes=[use_bbox])
                # Verify person is actually confident inside fast bbox, else re-run YOLOX
                if len(scores) == 0 or float(np.mean(scores[0, :17])) < 0.28:
                    kpts_3d, scores, _simcc, kpts_2d = self._wb3d(bgr_frame)
            else:
                kpts_3d, scores, _simcc, kpts_2d = self._wb3d(bgr_frame)
        except Exception:
            return empty

        if kpts_3d is None or len(kpts_3d) == 0:
            self._last_bbox = None
            return empty

        idx = self._select_person(kpts_3d, scores, kpts_2d, target_hint_2d)
        wb3 = np.asarray(kpts_3d[idx], dtype=np.float32)
        wb2 = np.asarray(kpts_2d[idx], dtype=np.float32)
        sc = np.asarray(scores[idx], dtype=np.float32)

        # Update tracked bbox from confident keypoints for smooth next-frame tracking
        good = sc[:23] > 0.30
        if np.sum(good) >= 6:
            h, w = bgr_frame.shape[:2]
            xs = wb2[:23][good, 0]
            ys = wb2[:23][good, 1]
            pad_x = max(60.0, (xs.max() - xs.min()) * 0.25)
            pad_y = max(70.0, (ys.max() - ys.min()) * 0.18)
            self._last_bbox = [
                max(0.0, float(xs.min() - pad_x)),
                max(0.0, float(ys.min() - pad_y)),
                min(float(w), float(xs.max() + pad_x)),
                min(float(h), float(ys.max() + pad_y)),
            ]
        else:
            self._last_bbox = None

        face_bs = np.zeros((len(ARKIT_BLENDSHAPES),), dtype=np.float32)
        face_valid = False
        if run_face:
            face_bs, face_valid = self._extract_face_blendshapes(bgr_frame, wb2, sc)

        return FrameAIResult(
            wb_3d=wb3,
            wb_2d=wb2,
            wb_scores=sc,
            person_found=True,
            face_blendshapes=face_bs,
            face_valid=face_valid,
        )

    def _extract_face_blendshapes(
        self, bgr_frame: np.ndarray, wb2: np.ndarray, scores: np.ndarray
    ) -> Tuple[np.ndarray, bool]:
        bs = np.zeros((len(ARKIT_BLENDSHAPES),), dtype=np.float32)
        h, w = bgr_frame.shape[:2]

        # Crop generous box around face landmarks (23..90) so MediaPipe works even at 3m distance!
        face_pts = wb2[WB["face_start"] : WB["face_end"]]
        face_sc = scores[WB["face_start"] : WB["face_end"]]
        good = face_sc > 0.25
        if np.sum(good) < 10:
            # Fallback to nose + eyes + ears
            head_pts = wb2[:5]
            head_sc = scores[:5]
            if np.sum(head_sc > 0.25) < 2:
                return bs, False
            pts = head_pts[head_sc > 0.25]
        else:
            pts = face_pts[good]

        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        side = max(x1 - x0, y1 - y0, 48.0) * 1.9
        ix0 = max(0, int(cx - side * 0.5))
        iy0 = max(0, int(cy - side * 0.5))
        ix1 = min(w, int(cx + side * 0.5))
        iy1 = min(h, int(cy + side * 0.5))

        if self._face_landmarker is not None and (ix1 - ix0) >= 32 and (iy1 - iy0) >= 32:
            try:
                import mediapipe as mp

                crop_bgr = bgr_frame[iy0:iy1, ix0:ix1]
                # Upscale small face crops cleanly for crisp landmark detection
                if crop_bgr.shape[0] < 192:
                    crop_bgr = cv2.resize(crop_bgr, (256, 256), interpolation=cv2.INTER_CUBIC)
                crop_rgb = np.ascontiguousarray(crop_bgr[:, :, ::-1])
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
                res = self._face_landmarker.detect(mp_img)
                if res.face_blendshapes and len(res.face_blendshapes) > 0:
                    name_to_idx = {n: i for i, n in enumerate(ARKIT_BLENDSHAPES)}
                    for cat in res.face_blendshapes[0]:
                        ci = name_to_idx.get(cat.category_name)
                        if ci is not None:
                            bs[ci] = float(np.clip(cat.score, 0.0, 1.0))
                    return bs, True
            except Exception:
                pass

        # Geometric fallback from RTMW3D 68 face landmarks (jawOpen, eyeBlink, mouthSmile, browInnerUp)
        if np.sum(good) >= 45:
            fp = face_pts  # 68-point iBUG layout
            iod = float(np.linalg.norm(fp[36] - fp[45])) + 1e-5
            name_to_idx = {n: i for i, n in enumerate(ARKIT_BLENDSHAPES)}

            # Mouth open (inner lips 62 vs 66)
            mouth_open = float(np.linalg.norm(fp[62] - fp[66])) / iod
            bs[name_to_idx["jawOpen"]] = float(np.clip((mouth_open - 0.04) / 0.35, 0.0, 1.0))

            # Eye Aspect Ratio (left eye 36..41, right eye 42..47 in image)
            ear_l = (np.linalg.norm(fp[37] - fp[41]) + np.linalg.norm(fp[38] - fp[40])) / (
                2.0 * np.linalg.norm(fp[36] - fp[39]) + 1e-5
            )
            ear_r = (np.linalg.norm(fp[43] - fp[47]) + np.linalg.norm(fp[44] - fp[46])) / (
                2.0 * np.linalg.norm(fp[42] - fp[45]) + 1e-5
            )
            bs[name_to_idx["eyeBlinkRight"]] = float(np.clip((0.26 - ear_l) / 0.14, 0.0, 1.0))
            bs[name_to_idx["eyeBlinkLeft"]] = float(np.clip((0.26 - ear_r) / 0.14, 0.0, 1.0))

            # Smile width (48 vs 54)
            smile_w = float(np.linalg.norm(fp[48] - fp[54])) / iod
            smile = float(np.clip((smile_w - 0.72) / 0.28, 0.0, 1.0))
            bs[name_to_idx["mouthSmileLeft"]] = smile
            bs[name_to_idx["mouthSmileRight"]] = smile
            return bs, True

        return bs, False

    def close(self) -> None:
        if self._face_landmarker is not None:
            try:
                self._face_landmarker.close()
            except Exception:
                pass
            self._face_landmarker = None
