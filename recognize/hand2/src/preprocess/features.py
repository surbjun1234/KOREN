"""특징 벡터 생성 -- 계획서 2.2절 그룹 A~F.

| 그룹 | 내용                                          | 차원 |
|------|-----------------------------------------------|------|
| A    | 기본 좌표 (상체12 + 양손21x2) x3               | 162  |
| B    | 손가락 관절각 (MCP/PIP/DIP x5 x2손)            | 30   |
| C    | 상대 위치 벡터 (5관계 x3)                      | 15   |
| D    | 손바닥 법선 (2손 x3)                           | 6    |
| E    | 속도/가속도 (A의 1차/2차 차분)                  | 324  |
| F    | 비수지 (눈썹 blendshape5 + 머리자세3)          | 8    |
|      | 합계                                           | 545  |

E(속도/가속도)는 반드시 **시간 리샘플 이전, 원본 30fps 프레임에서** 계산한다
(계획서 2.2절: "시간축을 늘린 뒤 계산하면 속도가 실제 속도가 아니게 된다").
"""
from __future__ import annotations

import numpy as np

from .landmarks import POSE_LANDMARK_NAMES
from .normalize import NormalizedSequence

# MediaPipe Hand 21점 표준 인덱스 기준, 손가락별 [손목, 관절1, 관절2, 관절3, 끝] 체인.
# 굽은각(bend angle) 3개(plan의 "MCP/PIP/DIP")는 체인 중간 3점에서 계산한다.
# 엄지는 해부학적으로 CMC/MCP/IP지만, 계획서가 5손가락에 동일한 3-관절각 표현을
# 요구하므로 동일한 체인 구조(손목-관절1-관절2-관절3-끝)로 통일해 계산한다.
FINGER_CHAINS = {
    "thumb": [0, 1, 2, 3, 4],
    "index": [0, 5, 6, 7, 8],
    "middle": [0, 9, 10, 11, 12],
    "ring": [0, 13, 14, 15, 16],
    "pinky": [0, 17, 18, 19, 20],
}
FINGER_ORDER = ["thumb", "index", "middle", "ring", "pinky"]

_NOSE_I = POSE_LANDMARK_NAMES.index("nose")
_L_SHOULDER_I = POSE_LANDMARK_NAMES.index("l_shoulder")
_R_SHOULDER_I = POSE_LANDMARK_NAMES.index("r_shoulder")


def _bend_angles(hand_xyz: np.ndarray) -> np.ndarray:
    """(T, 21, 3) 손 좌표 -> (T, 15) 굽은각(라디안), 손가락순서=FINGER_ORDER, 각 3개."""
    T = hand_xyz.shape[0]
    out = np.full((T, 15), np.nan, dtype=np.float32)
    col = 0
    for finger in FINGER_ORDER:
        chain = FINGER_CHAINS[finger]
        pts = hand_xyz[:, chain, :]  # (T, 5, 3)
        for i in range(1, 4):  # 중간 3점에서 굽은각 계산
            v1 = pts[:, i, :] - pts[:, i - 1, :]
            v2 = pts[:, i + 1, :] - pts[:, i, :]
            out[:, col] = _angle_between(v1, v2)
            col += 1
    return out


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """(T,3), (T,3) -> (T,) 라디안. 코사인 유사도의 arccos."""
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    denom = n1 * n2
    denom = np.where(denom < 1e-8, np.nan, denom)
    cos_sim = np.clip(np.sum(v1 * v2, axis=-1) / denom, -1.0, 1.0)
    return np.arccos(cos_sim).astype(np.float32)


def _palm_normal(hand_xyz: np.ndarray) -> np.ndarray:
    """(T, 21, 3) -> (T, 3) 손바닥 법선. wrist->index_MCP x wrist->pinky_MCP, 정규화."""
    wrist = hand_xyz[:, 0, :]
    index_mcp = hand_xyz[:, 5, :]
    pinky_mcp = hand_xyz[:, 17, :]
    v1 = index_mcp - wrist
    v2 = pinky_mcp - wrist
    normal = np.cross(v1, v2)
    norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-8, np.nan, norm)
    return (normal / norm).astype(np.float32)


def _relative_positions(seq: NormalizedSequence) -> np.ndarray:
    """(T, 15) -- 5개 관계(각 3차원 벡터): 양손목간, L손목-R어깨, R손목-L어깨, L손목-코, R손목-코."""
    l_wrist = seq.l_hand_xyz[:, 0, :]
    r_wrist = seq.r_hand_xyz[:, 0, :]
    nose = seq.body_xyz[:, _NOSE_I, :]
    l_shoulder = seq.body_xyz[:, _L_SHOULDER_I, :]
    r_shoulder = seq.body_xyz[:, _R_SHOULDER_I, :]

    rels = [
        r_wrist - l_wrist,       # 양 손목 간
        l_wrist - r_shoulder,    # 왼손목 - 반대쪽(오른) 어깨
        r_wrist - l_shoulder,    # 오른손목 - 반대쪽(왼) 어깨
        l_wrist - nose,          # 왼손목 - 코
        r_wrist - nose,          # 오른손목 - 코
    ]
    return np.concatenate(rels, axis=-1).astype(np.float32)  # (T, 15)


def build_static_features(seq: NormalizedSequence) -> dict[str, np.ndarray]:
    """그룹 A,B,C,D,F를 계산한다 (시간 무관, 프레임별 독립). 그룹명 -> (T, dim) 딕셔너리로 반환."""
    # A: 기본 좌표 -- 상체12 + 왼손21 + 오른손21 = 54점 x3 = 162
    a = np.concatenate(
        [seq.body_xyz, seq.l_hand_xyz, seq.r_hand_xyz], axis=1
    ).reshape(seq.body_xyz.shape[0], -1).astype(np.float32)  # (T, 162)

    # B: 손가락 관절각 -- 양손 각 15 = 30
    b = np.concatenate([_bend_angles(seq.l_hand_xyz), _bend_angles(seq.r_hand_xyz)], axis=-1)  # (T, 30)

    # C: 상대 위치 벡터 -- 15
    c = _relative_positions(seq)  # (T, 15)

    # D: 손바닥 법선 -- 양손 각 3 = 6
    d = np.concatenate([_palm_normal(seq.l_hand_xyz), _palm_normal(seq.r_hand_xyz)], axis=-1)  # (T, 6)

    # F: 비수지 -- 눈썹 blendshape 5 + 머리자세(yaw/pitch/roll) 3 = 8
    f = np.concatenate([seq.brow, seq.head_euler], axis=-1).astype(np.float32)  # (T, 8)

    return {"A": a, "B": b, "C": c, "D": d, "F": f}


def add_velocity_acceleration(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """그룹 E -- A(기본좌표)의 1차/2차 차분. 반드시 리샘플 전 원본 프레임에서 호출할 것.

    a: (T, 162). 반환: velocity (T,162), acceleration (T,162). 첫 프레임(들)은 0.
    """
    velocity = np.zeros_like(a)
    velocity[1:] = a[1:] - a[:-1]
    acceleration = np.zeros_like(a)
    acceleration[1:] = velocity[1:] - velocity[:-1]
    return velocity.astype(np.float32), acceleration.astype(np.float32)


def build_frame_features(seq: NormalizedSequence) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """전체 545차원 특징 벡터 시퀀스를 만든다. (T, 545)와 각 그룹의 [start,end) 인덱스 맵을 반환.

    순서: A(162) B(30) C(15) D(6) E_velocity(162) E_accel(162) F(8) = 545
    """
    static = build_static_features(seq)
    velocity, accel = add_velocity_acceleration(static["A"])

    blocks = [
        ("A", static["A"]),
        ("B", static["B"]),
        ("C", static["C"]),
        ("D", static["D"]),
        ("E_velocity", velocity),
        ("E_accel", accel),
        ("F", static["F"]),
    ]
    layout: dict[str, tuple[int, int]] = {}
    offset = 0
    for name, arr in blocks:
        layout[name] = (offset, offset + arr.shape[1])
        offset += arr.shape[1]

    features = np.concatenate([arr for _, arr in blocks], axis=-1).astype(np.float32)
    return features, layout
