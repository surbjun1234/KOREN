"""결측 보간 + 어깨중심 정규화 -- 계획서 2.1절 2~3단계.

- 결측 보간: 선형 보간, 연속 결측 길이가 임계치(MAX_GAP_FRAMES)를 넘으면
  보간하지 않고 결측으로 남긴다("짧은 글로스에서 대부분이 보간값이면 학습에 해롭다").
- 정규화: 매 프레임 어깨 중점을 원점으로, 어깨너비를 1로 스케일.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landmarks import FrameLandmarks, POSE_LANDMARK_NAMES

MAX_GAP_FRAMES = 10


def stack_sequence(frames: list[FrameLandmarks]) -> dict[str, np.ndarray]:
    """FrameLandmarks 리스트를 시간축으로 쌓은 배열 딕셔너리로 변환."""
    return {
        "body_xyz": np.stack([f.body_xyz for f in frames]),                              # (T,12,3)
        "body_conf": np.stack([f.body_conf for f in frames]),                            # (T,12)
        "l_hand_xyz": np.stack([f.left_hand_xyz for f in frames]),                       # (T,21,3)
        "l_hand_conf": np.array([1.0 if f.left_hand_conf else 0.0 for f in frames], dtype=np.float32),   # (T,)
        "r_hand_xyz": np.stack([f.right_hand_xyz for f in frames]),                      # (T,21,3)
        "r_hand_conf": np.array([1.0 if f.right_hand_conf else 0.0 for f in frames], dtype=np.float32),  # (T,)
        "brow": np.stack([f.brow_blendshapes for f in frames]),                          # (T,5)
        "head_euler": np.stack([f.head_euler for f in frames]),                          # (T,3)
        "face_conf": np.array([1.0 if f.face_conf else 0.0 for f in frames], dtype=np.float32),          # (T,)
    }


def _interp_1d_track(values: np.ndarray, valid: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """시간축 하나(D차원 값)에 대해 결측 구간을 선형보간. in-place 아님, 복사본 반환.

    values: (T, D)
    valid:  (T,) bool -- True면 그 프레임의 값이 실제 검출값
    반환: (보간된 values, 보간 후 유효성(1=원래유효 또는 보간됨, 0=여전히 결측))
    """
    T = values.shape[0]
    out = values.copy()
    out_valid = valid.astype(np.float32).copy()
    if valid.all() or not valid.any():
        return out, out_valid

    i = 0
    while i < T:
        if valid[i]:
            i += 1
            continue
        j = i
        while j < T and not valid[j]:
            j += 1
        gap_len = j - i
        has_left, has_right = i > 0, j < T
        if has_left and has_right and gap_len <= max_gap:
            left_val, right_val = out[i - 1], out[j]
            for k in range(gap_len):
                t = (k + 1) / (gap_len + 1)
                out[i + k] = (1 - t) * left_val + t * right_val
            out_valid[i:j] = 1.0
        # gap_len > max_gap 이거나 앞/뒤 경계(문장 시작/끝)에 걸친 결측은
        # 보간하지 않고 그대로 결측(out_valid=0, out 값은 NaN 유지)으로 남긴다.
        i = j
    return out, out_valid


def fill_gaps_per_point(xyz: np.ndarray, conf: np.ndarray, max_gap: int = MAX_GAP_FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """점마다 독립적으로 결측을 채운다 (예: pose 12관절, 관절별 검출 여부가 다름).

    xyz: (T, N, 3), conf: (T, N)
    """
    T, N, D = xyz.shape
    out_xyz = xyz.copy()
    out_conf = np.zeros((T, N), dtype=np.float32)
    for n in range(N):
        valid = conf[:, n] > 0
        filled, filled_valid = _interp_1d_track(xyz[:, n, :], valid, max_gap)
        out_xyz[:, n, :] = filled
        out_conf[:, n] = filled_valid
    return out_xyz, out_conf


def fill_gaps_whole(xyz: np.ndarray, conf: np.ndarray, max_gap: int = MAX_GAP_FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """한 프레임 안에서 전체 블록(예: 손 21점)이 통째로 검출되거나 안 되는 경우.

    xyz: (T, N, 3), conf: (T,) -- 프레임 단위 유효성 하나
    """
    T, N, D = xyz.shape
    valid = conf > 0
    flat = xyz.reshape(T, N * D)
    filled_flat, filled_valid = _interp_1d_track(flat, valid, max_gap)
    return filled_flat.reshape(T, N, D), filled_valid


@dataclass
class NormalizedSequence:
    body_xyz: np.ndarray       # (T, 12, 3) 정규화됨, 어깨중심원점/어깨너비=1 스케일
    body_conf: np.ndarray      # (T, 12) 1=유효(원본 또는 보간), 0=결측
    l_hand_xyz: np.ndarray     # (T, 21, 3)
    l_hand_conf: np.ndarray    # (T,)
    r_hand_xyz: np.ndarray     # (T, 21, 3)
    r_hand_conf: np.ndarray    # (T,)
    brow: np.ndarray           # (T, 5)
    head_euler: np.ndarray     # (T, 3)
    face_conf: np.ndarray      # (T,)
    dominant_hand: str         # "left" | "right"


def normalize_sequence(frames: list[FrameLandmarks], dominant_hand: str = "right") -> NormalizedSequence:
    """계획서 2.1절 2~3단계 전체 적용.

    dominant_hand는 어노테이션의 sl_speaker_hand ("right_handed"/"left_handed")에서 온다.
    """
    seq = stack_sequence(frames)

    body_xyz, body_conf = fill_gaps_per_point(seq["body_xyz"], seq["body_conf"])
    l_xyz, l_conf = fill_gaps_whole(seq["l_hand_xyz"], seq["l_hand_conf"])
    r_xyz, r_conf = fill_gaps_whole(seq["r_hand_xyz"], seq["r_hand_conf"])

    l_i = POSE_LANDMARK_NAMES.index("l_shoulder")
    r_i = POSE_LANDMARK_NAMES.index("r_shoulder")
    center = (body_xyz[:, l_i, :2] + body_xyz[:, r_i, :2]) / 2                                   # (T,2)
    width = np.linalg.norm(body_xyz[:, l_i, :2] - body_xyz[:, r_i, :2], axis=-1)                 # (T,)
    width_safe = np.where(width < 1e-6, np.nan, width)

    def _norm(xyz: np.ndarray) -> np.ndarray:
        out = xyz.copy()
        out[..., 0] = (xyz[..., 0] - center[:, None, 0]) / width_safe[:, None]
        out[..., 1] = (xyz[..., 1] - center[:, None, 1]) / width_safe[:, None]
        out[..., 2] = xyz[..., 2] / width_safe[:, None]  # z는 이동 보정 없이 스케일만
        return out

    return NormalizedSequence(
        body_xyz=_norm(body_xyz), body_conf=body_conf,
        l_hand_xyz=_norm(l_xyz), l_hand_conf=l_conf,
        r_hand_xyz=_norm(r_xyz), r_hand_conf=r_conf,
        brow=seq["brow"], head_euler=seq["head_euler"], face_conf=seq["face_conf"],
        dominant_hand=dominant_hand,
    )
