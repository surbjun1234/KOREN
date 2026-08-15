"""WORD 전용(zfix) 모션 클립의 X축을 좌우반전(mirror)해서 별도 폴더에 만든다.
원본(motion_library_word_only_zfix/)은 안 건드리고, StreamingAssets에 배포된 것과 동일한
소스(사람/병원/가다)만 대상으로 한다. 사용자 요청(2026-08-14): "미디어파이프를 좌우반전해서
적용해야할거같아" -- 아바타 왼손/오른손이 실제 손과 반대로 보이는 문제(손목 꼬임/앞뒤 순서
버그와 겹쳐 계속 헷갈렸던 부분)를 데이터 단에서 좌우반전으로 교정해본다.

출력: hyoseon/motion_library_word_only_mirrored/<gloss>.json (기존 폴더는 안 건드림)
"""
from __future__ import annotations

import json
from pathlib import Path

SRC_DIR = Path(__file__).parent.parent / "motion_library_word_only_zfix"
OUT_DIR = Path(__file__).parent.parent / "motion_library_word_only_mirrored"

WORDS = ["사람", "병원", "가다"]


def mirror_x(points: list[float]) -> list[float]:
    mirrored = list(points)
    for i in range(0, len(mirrored), 3):
        mirrored[i] = -mirrored[i]
    return mirrored


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    for word in WORDS:
        src_path = SRC_DIR / f"{word}.json"
        data = json.load(open(src_path, encoding="utf-8"))
        for frame in data["frames"]:
            frame["points"] = mirror_x(frame["points"])

        out_path = OUT_DIR / f"{word}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"{word}: {len(data['frames'])}프레임 X축 반전 완료 -> {out_path}")

    print(f"\n완료 (원본 {SRC_DIR}는 안 건드림, 출력: {OUT_DIR})")


if __name__ == "__main__":
    main()
