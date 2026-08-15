"""WORD(단어 단독 녹화) 카테고리에만 있는 단어로 문장을 구성해 모션 클립을 만든다.
SEN(문장에서 자름) 폴백 없이 순수 WORD 소스만 사용 (사용자 결정, 2026-08-14).

WORD 카테고리 24만개 파일 전체를 훑어서(read-only) npz까지 존재하는 단어를 확인한 결과
"가다/사람/병원" 3개만 찾았다 -- 이걸로 "사람 병원 가다"(사람이 병원에 가다) 문장 구성.

    가다: NIA_SL_WORD0943_REAL01_F 1.217~2.224s
    사람: NIA_SL_WORD1242_REAL01_F 1.765~2.889s
    병원: NIA_SL_WORD1496_REAL01_F 1.679~2.58s

출력: hyoseon/motion_library_word_only/<gloss>.json (기존 motion_library/는 안 건드림)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from build_motion_library import safe_filename, to_unity_space, gesture_frame_range

NPZ_DIR = Path(__file__).parent / "_landmarks_aihub_noface_copy"
OUT_DIR = Path(__file__).parent.parent / "motion_library_word_only"

WORDS = {
    "사람": ("NIA_SL_WORD1242_REAL01_F", 1.765, 2.889),
    "병원": ("NIA_SL_WORD1496_REAL01_F", 1.679, 2.58),
    "가다": ("NIA_SL_WORD0943_REAL01_F", 1.217, 2.224),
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
