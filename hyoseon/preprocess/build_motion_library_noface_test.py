"""VM의 landmarks_aihub_noface(얼굴 랜드마커 뺀, 더 최신/많은 버전)에서 복사해온 npz
4개로 "여기/지하철/가다/도착" 모션 클립을 만든다. 기존 hyoseon/motion_library/,
config.py, build_motion_library_aihub_full.py는 전혀 건드리지 않고 별도 스크립트/폴더로만
돌린다.

npz는 VM에서 읽기 전용으로 복사만 해온 것 (_landmarks_aihub_noface_copy/), video_id/구간은
VM에서 read-only로 조회한 morpheme 인덱스 결과 그대로 사용.

WORD(단어 단독 녹화) 우선, 없으면 SEN(문장에서 자름) 폴백 정책(사용자 결정, 2026-08-14):
WORD 카테고리 24만개 파일을 전부 뒤져봤는데 "여기/지하철/도착"은 WORD 버전이 아예 없고
"가다"만 있었다 -- WORD 카테고리가 명사/동작동사 위주라 지시어("여기")나 "도착" 같은 건
따로 안 찍힌 것으로 보임. 그래서 가다만 WORD로 교체하고 나머지 3개는 SEN 폴백 유지:
    여기:   NIA_SL_SEN0005_REAL01_F  1.084~2.028s  (SEN 폴백, WORD 없음)
    가다:   NIA_SL_WORD0943_REAL01_F 1.217~2.224s  (WORD 우선 -- 2026-08-14 교체)
    지하철: NIA_SL_SEN0063_REAL01_F  1.625~2.48s   (SEN 폴백, WORD 없음)
    도착:   NIA_SL_SEN0089_REAL01_F  2.296~2.796s  (SEN 폴백, WORD 없음)

출력: hyoseon/motion_library_noface_test/<gloss>.json (기존 motion_library/는 안 건드림)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from build_motion_library import safe_filename, to_unity_space, gesture_frame_range

NPZ_DIR = Path(__file__).parent / "_landmarks_aihub_noface_copy"
OUT_DIR = Path(__file__).parent.parent / "motion_library_noface_test"

WORDS = {
    "여기": ("NIA_SL_SEN0005_REAL01_F", 1.084, 2.028),
    "가다": ("NIA_SL_WORD0943_REAL01_F", 1.217, 2.224),
    "지하철": ("NIA_SL_SEN0063_REAL01_F", 1.625, 2.48),
    "도착": ("NIA_SL_SEN0089_REAL01_F", 2.296, 2.796),
}


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    for word, (video_id, start, end) in WORDS.items():
        npz_path = NPZ_DIR / f"{video_id}.npz"
        npz = np.load(npz_path)
        features = npz["features"]
        fps = float(npz["fps"])
        total_frames = features.shape[0]

        block_a = features[:, 0:162].reshape(total_frames, 54, 3)
        start_f, end_f = gesture_frame_range(start, end, fps, total_frames)

        frames = []
        for i in range(start_f, end_f):
            pts = to_unity_space(block_a[i])
            frames.append({"points": pts.reshape(-1).astype(float).tolist()})

        out_path = OUT_DIR / f"{safe_filename(word)}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"gloss_id": word, "fps": fps, "frames": frames}, f, ensure_ascii=False)
        print(f"{word}: {len(frames)}프레임 -> {out_path}")

    print(f"\n완료 (기존 motion_library/는 안 건드림, 출력: {OUT_DIR})")


if __name__ == "__main__":
    main()
