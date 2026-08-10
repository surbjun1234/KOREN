"""랜드마크 추출 + 정규화 스모크 테스트. 예시/ 영상 1개로 형태·값 범위를 확인한다."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.preprocess.landmarks import extract_video
from src.preprocess.normalize import normalize_sequence

VIDEO = Path(__file__).resolve().parents[3] / "예시" / "VXPAKOKS250392950.mp4"  # 예시/는 repo 루트, recognize/hand2/ 밖


def main() -> None:
    t0 = time.time()
    frames = extract_video(VIDEO)
    t1 = time.time()
    print(f"프레임 수: {len(frames)}  (추출 소요 {t1 - t0:.1f}s)")

    body_detected = sum(1 for f in frames if f.body_conf.sum() > 0)
    l_hand_detected = sum(1 for f in frames if f.left_hand_conf)
    r_hand_detected = sum(1 for f in frames if f.right_hand_conf)
    face_detected = sum(1 for f in frames if f.face_conf)
    print(f"pose 검출: {body_detected}/{len(frames)}")
    print(f"왼손 검출: {l_hand_detected}/{len(frames)}  오른손 검출: {r_hand_detected}/{len(frames)}")
    print(f"얼굴 검출: {face_detected}/{len(frames)}")

    seq = normalize_sequence(frames, dominant_hand="right")
    print(f"body_xyz shape: {seq.body_xyz.shape}, nan 비율: {np.isnan(seq.body_xyz).mean():.3f}")
    print(f"r_hand_xyz shape: {seq.r_hand_xyz.shape}, nan 비율: {np.isnan(seq.r_hand_xyz).mean():.3f}")
    print(f"body_conf 유효비율: {seq.body_conf.mean():.3f}")
    print(f"r_hand_conf 유효비율: {seq.r_hand_conf.mean():.3f}")

    # 어깨너비=1 정규화 확인: 정규화 후 두 어깨 사이 거리가 항상 1에 가까운지
    from src.preprocess.landmarks import POSE_LANDMARK_NAMES
    l_i, r_i = POSE_LANDMARK_NAMES.index("l_shoulder"), POSE_LANDMARK_NAMES.index("r_shoulder")
    valid_frames = seq.body_conf[:, l_i] * seq.body_conf[:, r_i] > 0
    shoulder_dist = np.linalg.norm(
        seq.body_xyz[valid_frames, l_i, :2] - seq.body_xyz[valid_frames, r_i, :2], axis=-1
    )
    print(f"정규화 후 어깨너비 (기대값 1.0): mean={shoulder_dist.mean():.4f}, std={shoulder_dist.std():.4f}")

    print("\n첫 프레임 body_xyz (정규화됨):")
    print(seq.body_xyz[0])


if __name__ == "__main__":
    main()
