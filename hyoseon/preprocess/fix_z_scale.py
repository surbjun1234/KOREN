"""MediaPipe Z축 경험적 보정. 원본(normalize.py, motion_library/ 등)은 전혀 안 건드리고
별도 복사본만 만든다.

문제: MediaPipe의 Z좌표는 X/Y와 학습 데이터 자체가 다르다(Z는 순수 합성 데이터로만 학습,
X/Y는 실제+합성 혼합 -- 공식 문서/여러 자료에서 확인됨). normalize.py의 _norm()은 X,Y,Z를
전부 같은 어�깨너비 스칼라 하나로 나누는데, 애초에 Z의 원본 스케일 자체가 X,Y랑 다르게
나오는 문제라 같은 값으로 나눠도 안 맞는다(실측 확인: X 표준편차 0.51 vs Z 표준편차 1.85,
2026-08-14).

고치는 방법: 클립 전체(모든 프레임, 54점) 기준으로 X와 Z의 표준편차 비율을 구해서 Z에
곱해준다. 그 전에 목(NECK) Z를 기준으로 Z를 원점 이동(X,Y가 어깨중심으로 원점 이동되는 것과
동일한 취급)한다. 이건 정식 해결이 아니라 경험적(휴리스틱) 보정이다 -- 논문에서 이 방식으로
Z를 고쳤다는 특정 사례는 못 찾았고, 대부분 논문은 Z를 아예 안 쓰거나 각자 경험적으로
재조정한다(2026-08-14 조사).

사용:
    python fix_z_scale.py 여기 지하철 가다 도착 --src-dir ../motion_library_noface_test_wristfix
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from config import MOTION_LIBRARY_DIR

NECK = 1


def fix_clip(data: dict) -> tuple[dict, float]:
    frames = np.array([fr["points"] for fr in data["frames"]], dtype=np.float32)  # (T, 162)
    pts = frames.reshape(-1, 54, 3)  # (T, 54, 3)

    # 목(NECK) Z를 원점으로 이동 -- X,Y가 어깨중심으로 원점 이동되는 것과 동일한 취급.
    neck_z = pts[:, NECK, 2:3]  # (T,1)
    z_centered = pts[..., 2] - neck_z  # (T,54)

    x_std = pts[..., 0].std()
    z_std = z_centered.std()
    factor = x_std / z_std if z_std > 1e-6 else 1.0

    fixed = pts.copy()
    fixed[..., 2] = z_centered * factor + neck_z  # 원점은 유지, 퍼짐만 보정

    out = dict(data)
    out["frames"] = [{"points": fixed[i].reshape(-1).astype(float).tolist()} for i in range(fixed.shape[0])]
    return out, factor


def main() -> None:
    parser = argparse.ArgumentParser(description="Z축 경험적 보정 (X 표준편차에 맞춰 Z 퍼짐 재조정, 원본 보존)")
    parser.add_argument("gloss_ids", nargs="+")
    parser.add_argument("--src-dir", default=None, help="입력 폴더 (기본: hyoseon/motion_library)")
    parser.add_argument("--out-dir", default=None, help="출력 폴더 (기본: motion_library 옆의 motion_library_zfix)")
    args = parser.parse_args()

    src_dir = Path(args.src_dir) if args.src_dir else MOTION_LIBRARY_DIR
    out_dir = Path(args.out_dir) if args.out_dir else MOTION_LIBRARY_DIR.parent / "motion_library_zfix"
    out_dir.mkdir(parents=True, exist_ok=True)

    for gloss_id in args.gloss_ids:
        src = src_dir / f"{gloss_id}.json"
        if not src.exists():
            print(f"  없음, 건너뜀: {src}")
            continue
        with open(src, "r", encoding="utf-8") as f:
            data = json.load(f)
        fixed, factor = fix_clip(data)
        dst = out_dir / f"{gloss_id}.json"
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(fixed, f, ensure_ascii=False)
        print(f"  {gloss_id}: Z 보정 계수={factor:.3f} -> {dst}")

    print(f"\n완료 (원본은 그대로, 복사본만 생성됨: {out_dir})")


if __name__ == "__main__":
    main()
