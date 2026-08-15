"""hyoseon/motion_library/<gloss_id>.json의 손 좌표를 몸통(pose) 손목 위치에 재고정한다.

문제: MediaPipe Pose의 손목 추정과 MediaPipe Hands 자체의 손목(랜드마크 0)이 서로 다른
모델에서 독립적으로 나와 종종 어긋난다(특히 AIHub 소스 일부 클립에서 크게 어긋남 --
실측 확인, 2026-08-13/14). 알려진 MediaPipe 이슈(google/mediapipe#3879)이고, SMPL-X 계열
전신 3D 복원 연구(HybrIK-X, DPoser-X 등)도 같은 문제를 "손을 몸통 손목 기준으로
재배치(root-relative re-anchoring)"해서 푼다.

고치는 방법: 프레임마다 (몸통 손목 위치 - 손 자체 손목 위치)만큼 그 손의 21점 전체를
평행이동한다. 손 모양(관절 간 상대 각도/거리)은 전혀 안 바꾸고 위치만 옮기는 것 -- 손의
"모양"은 Hand 모델을 그대로 신뢰하고, "몸통에 어디 붙어있는지"만 Pose 모델 기준으로
맞춘다.

원본을 건드리지 않고 별도 출력 폴더에 복사본을 만든다 -- 먼저 이걸로 검증한 뒤에나
normalize.py 본 파이프라인에 반영할지 결정한다.

사용:
    python fix_wrist_anchor.py 여기 지하철 가다 도착
    python fix_wrist_anchor.py 여기 지하철 가다 도착 --out-dir ../motion_library_wristfix
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from config import MOTION_LIBRARY_DIR

L_WRIST, R_WRIST = 6, 7
L_HAND, R_HAND = 12, 33
HAND_N = 21


def fix_clip(data: dict) -> dict:
    frames = np.array([fr["points"] for fr in data["frames"]], dtype=np.float32)  # (T, 162)
    pts = frames.reshape(-1, 54, 3)  # (T, 54, 3)

    l_offset = pts[:, L_WRIST, :] - pts[:, L_HAND, :]  # (T, 3) -- 손 자체 손목 -> 몸통 손목
    r_offset = pts[:, R_WRIST, :] - pts[:, R_HAND, :]

    fixed = pts.copy()
    fixed[:, L_HAND:L_HAND + HAND_N, :] += l_offset[:, None, :]
    fixed[:, R_HAND:R_HAND + HAND_N, :] += r_offset[:, None, :]

    out = dict(data)
    out["frames"] = [{"points": fixed[i].reshape(-1).astype(float).tolist()} for i in range(fixed.shape[0])]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="모션 라이브러리 손 좌표를 몸통 손목에 재고정 (원본 보존, 복사본 생성)")
    parser.add_argument("gloss_ids", nargs="+")
    parser.add_argument("--src-dir", default=None, help="입력 폴더 (기본: hyoseon/motion_library)")
    parser.add_argument("--out-dir", default=None, help="출력 폴더 (기본: motion_library 옆의 motion_library_wristfix)")
    args = parser.parse_args()

    src_dir = Path(args.src_dir) if args.src_dir else MOTION_LIBRARY_DIR
    out_dir = Path(args.out_dir) if args.out_dir else MOTION_LIBRARY_DIR.parent / "motion_library_wristfix"
    out_dir.mkdir(parents=True, exist_ok=True)

    for gloss_id in args.gloss_ids:
        src = src_dir / f"{gloss_id}.json"
        if not src.exists():
            print(f"  없음, 건너뜀: {src}")
            continue
        with open(src, "r", encoding="utf-8") as f:
            data = json.load(f)
        fixed = fix_clip(data)
        dst = out_dir / f"{gloss_id}.json"
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(fixed, f, ensure_ascii=False)
        print(f"  {gloss_id}: {src} -> {dst}")

    print(f"\n완료 (원본은 그대로, 복사본만 생성됨: {out_dir})")


if __name__ == "__main__":
    main()
