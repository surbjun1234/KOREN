"""MediaPipe 랜드마크 추출 -- 계획서 2.1절 "추출" 단계.

pose_landmarker_lite / hand_landmarker / face_landmarker 3종을 프레임 단위로 묶어서
호출하고, 2.2절 특징 생성에 필요한 부위별 좌표를 반환한다.

hand2는 hand 폴더와 독립적으로 새로 작성한다 (계획서 Context 참고). 다만 "원본
프레임에 얼굴 검출기를 그대로 돌리면 검출률이 급격히 떨어진다" 같은 MediaPipe 자체의
동작 특성은 어느 구현이든 마찬가지로 마주치는 사실이라 동일하게 대응한다(코 주변 크롭
후 재검출).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

# 계획서 2.2 그룹A: 상체 12관절(코·목·어깨2·팔꿈치2·손목2·눈2·귀2).
# "목"은 MediaPipe Pose에 없는 랜드마크라 어깨 중점으로 계산한다.
POSE_LANDMARK_NAMES = [
    "nose", "neck", "l_shoulder", "r_shoulder",
    "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_eye", "r_eye", "l_ear", "r_ear",
]
_POSE_IDX = {  # MediaPipe Pose 33점 표준 인덱스
    "nose": 0, "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow": 13, "r_elbow": 14, "l_wrist": 15, "r_wrist": 16,
    "l_eye": 2, "r_eye": 5, "l_ear": 7, "r_ear": 8,
}

HAND_N_POINTS = 21

# 계획서 2.2 그룹F: 눈썹 blendshape 5개 (의문문 표지 Ebu 등과 대응)
BROW_BLENDSHAPE_NAMES = [
    "browInnerUp", "browDownLeft", "browDownRight",
    "browOuterUpLeft", "browOuterUpRight",
]


@dataclass
class FrameLandmarks:
    """프레임 하나에서 추출한 랜드마크 원시 결과. 결측은 NaN으로 표시."""

    body_xyz: np.ndarray          # (12, 3)
    body_conf: np.ndarray         # (12,) 0/1
    left_hand_xyz: np.ndarray     # (21, 3)
    left_hand_conf: bool
    right_hand_xyz: np.ndarray    # (21, 3)
    right_hand_conf: bool
    brow_blendshapes: np.ndarray  # (5,) 0~1
    head_euler: np.ndarray        # (3,) yaw/pitch/roll, radians
    face_conf: bool


def _load_model_bytes(name: str) -> bytes:
    """모델 파일을 바이트로 읽어 반환.

    Windows에서 MediaPipe 네이티브 라이브러리가 비-ASCII(한글) 경로의 모델 파일을
    model_asset_path로 열지 못하는 문제가 있어(RuntimeError: Unable to open file),
    Python으로 직접 읽어 model_asset_buffer로 넘긴다. 경로 인코딩과 무관하게 동작한다.
    """
    return (MODELS_DIR / name).read_bytes()


class TasksLandmarker:
    """Pose/Hand/Face 3종 MediaPipe Tasks 검출기를 묶어서 관리하는 클래스."""

    def __init__(self, fps: float = 30.0):
        self._pose = mp_vision.PoseLandmarker.create_from_options(
            mp_vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=_load_model_bytes("pose_landmarker_lite.task")),
                running_mode=mp_vision.RunningMode.VIDEO,
                min_pose_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        self._hand = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=_load_model_bytes("hand_landmarker.task")),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.4,
                min_hand_presence_confidence=0.4,
                min_tracking_confidence=0.3,
            )
        )
        self._face = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=_load_model_bytes("face_landmarker.task")),
                running_mode=mp_vision.RunningMode.IMAGE,
                min_face_detection_confidence=0.4,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )
        self._fps = fps
        self._frame_idx = 0

    def close(self) -> None:
        self._pose.close()
        self._hand.close()
        self._face.close()

    def __enter__(self) -> "TasksLandmarker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def process_frame(self, frame_bgr: np.ndarray) -> FrameLandmarks:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int(self._frame_idx * 1000 / self._fps)

        pose_result = self._pose.detect_for_video(mp_image, ts_ms)
        body_xyz, body_conf = self._extract_pose(pose_result)

        hand_result = self._hand.detect_for_video(mp_image, ts_ms)
        l_xyz, l_conf, r_xyz, r_conf = self._assign_hands(hand_result, body_xyz, body_conf)

        face_crop = self._crop_face_region(frame_bgr, body_xyz, body_conf)
        face_result = None
        if face_crop is not None:
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            face_result = self._face.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=face_rgb))
        brow, head_euler, face_conf = self._extract_face(face_result)

        self._frame_idx += 1
        return FrameLandmarks(
            body_xyz=body_xyz, body_conf=body_conf,
            left_hand_xyz=l_xyz, left_hand_conf=l_conf,
            right_hand_xyz=r_xyz, right_hand_conf=r_conf,
            brow_blendshapes=brow, head_euler=head_euler, face_conf=face_conf,
        )

    # ---- pose ----
    def _extract_pose(self, result) -> tuple[np.ndarray, np.ndarray]:
        body_xyz = np.full((12, 3), np.nan, dtype=np.float32)
        body_conf = np.zeros(12, dtype=np.float32)
        if not result.pose_landmarks:
            return body_xyz, body_conf

        lm = result.pose_landmarks[0]  # 화자 1명 가정
        for i, name in enumerate(POSE_LANDMARK_NAMES):
            if name == "neck":
                continue
            p = lm[_POSE_IDX[name]]
            body_xyz[i] = [p.x, p.y, p.z]
            vis = getattr(p, "visibility", None)
            body_conf[i] = 1.0 if vis is None else float(vis > 0.5)

        neck_i = POSE_LANDMARK_NAMES.index("neck")
        l_i, r_i = POSE_LANDMARK_NAMES.index("l_shoulder"), POSE_LANDMARK_NAMES.index("r_shoulder")
        if body_conf[l_i] > 0 and body_conf[r_i] > 0:
            body_xyz[neck_i] = (body_xyz[l_i] + body_xyz[r_i]) / 2
            body_conf[neck_i] = 1.0
        return body_xyz, body_conf

    # ---- hands ----
    # MediaPipe의 handedness 라벨은 두 손이 겹치면 종종 틀린다. pose가 알려주는
    # 손목 위치와 더 가까운 쪽으로 배정하고, pose가 없을 때만 라벨을 그대로 쓴다.
    def _assign_hands(self, result, body_xyz, body_conf):
        l_xyz = np.full((21, 3), np.nan, dtype=np.float32)
        r_xyz = np.full((21, 3), np.nan, dtype=np.float32)
        l_conf, r_conf = False, False
        if not result.hand_landmarks:
            return l_xyz, l_conf, r_xyz, r_conf

        l_wrist_i, r_wrist_i = POSE_LANDMARK_NAMES.index("l_wrist"), POSE_LANDMARK_NAMES.index("r_wrist")
        pose_l = body_xyz[l_wrist_i] if body_conf[l_wrist_i] > 0 else None
        pose_r = body_xyz[r_wrist_i] if body_conf[r_wrist_i] > 0 else None

        for hand_lm, handedness in zip(result.hand_landmarks, result.handedness):
            pts = np.array([[p.x, p.y, p.z] for p in hand_lm], dtype=np.float32)
            wrist_pt = pts[0]
            label = handedness[0].category_name  # "Left"/"Right"

            if pose_l is not None and pose_r is not None:
                assign_left = np.linalg.norm(wrist_pt[:2] - pose_l[:2]) < np.linalg.norm(wrist_pt[:2] - pose_r[:2])
            else:
                assign_left = label == "Left"

            if assign_left:
                l_xyz, l_conf = pts, True
            else:
                r_xyz, r_conf = pts, True
        return l_xyz, l_conf, r_xyz, r_conf

    # ---- face ----
    # 원본 프레임 그대로 얼굴 검출기를 돌리면 상반신 대비 얼굴 비율이 작아 검출률이
    # 크게 떨어진다. pose로 찾은 코 위치를 중심으로 어깨너비 비례 정사각형을 잘라 재검출한다.
    def _crop_face_region(self, frame_bgr, body_xyz, body_conf):
        h, w = frame_bgr.shape[:2]
        nose_i = POSE_LANDMARK_NAMES.index("nose")
        l_i, r_i = POSE_LANDMARK_NAMES.index("l_shoulder"), POSE_LANDMARK_NAMES.index("r_shoulder")
        if body_conf[nose_i] == 0 or body_conf[l_i] == 0 or body_conf[r_i] == 0:
            return None

        nose_px = np.array([body_xyz[nose_i, 0] * w, body_xyz[nose_i, 1] * h])
        shoulder_w_px = float(np.linalg.norm((body_xyz[l_i, :2] - body_xyz[r_i, :2]) * [w, h]))
        side = int(np.clip(max(shoulder_w_px * 2.4, 160), 0, min(h, w)))
        if side <= 0:
            return None

        x0 = int(np.clip(nose_px[0] - side / 2, 0, max(w - side, 0)))
        y0 = int(np.clip(nose_px[1] - side / 2, 0, max(h - side, 0)))
        crop = frame_bgr[y0:y0 + side, x0:x0 + side]
        return crop if crop.size else None

    def _extract_face(self, result):
        brow = np.full(5, np.nan, dtype=np.float32)
        head_euler = np.full(3, np.nan, dtype=np.float32)
        if result is None or not result.face_blendshapes:
            return brow, head_euler, False

        scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
        for i, name in enumerate(BROW_BLENDSHAPE_NAMES):
            brow[i] = scores.get(name, np.nan)

        if result.facial_transformation_matrixes:
            mat = np.array(result.facial_transformation_matrixes[0])[:3, :3]
            head_euler[:] = _rotation_matrix_to_euler(mat)
        return brow, head_euler, True


def _rotation_matrix_to_euler(rot: np.ndarray) -> np.ndarray:
    """3x3 회전행렬 -> (yaw, pitch, roll) 라디안."""
    sy = float(np.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2))
    singular = sy < 1e-6
    if not singular:
        pitch = np.arctan2(-rot[2, 0], sy)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        roll = np.arctan2(rot[2, 1], rot[2, 2])
    else:
        pitch = np.arctan2(-rot[2, 0], sy)
        yaw = 0.0
        roll = np.arctan2(-rot[1, 2], rot[1, 1])
    return np.array([yaw, pitch, roll], dtype=np.float32)


def extract_video(
    video_path: Path, fps: float | None = None, landmarker: "TasksLandmarker | None" = None
) -> list[FrameLandmarks]:
    """영상 파일 하나를 처음부터 끝까지 처리해 프레임별 결과 리스트를 반환한다.

    landmarker를 안 넘기면(기존 동작) 이 호출 안에서 만들고 닫는다. 대량 배치 처리
    (Phase 0.5)에서는 영상마다 3개 모델을 다시 로드하는 비용이 지배적이라 -- 실측
    영상당 수십 초 중 대부분이 모델/GPU 컨텍스트 초기화였다 -- 호출측이 landmarker를
    만들어 재사용하면 그 비용이 프로세스당 1회로 줄어든다. frame_idx가 landmarker에
    누적되므로 여러 영상에 걸쳐 타임스탬프가 계속 증가만 하는데, MediaPipe VIDEO 모드는
    단조증가만 요구하므로 문제없다."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"영상을 열 수 없음: {video_path}")
    src_fps = fps or cap.get(cv2.CAP_PROP_FPS) or 30.0

    results: list[FrameLandmarks] = []
    owns_landmarker = landmarker is None
    lm = landmarker or TasksLandmarker(fps=src_fps)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results.append(lm.process_frame(frame))
    finally:
        cap.release()
        if owns_landmarker:
            lm.close()
    return results
