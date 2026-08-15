"""StreamingAssets에 배포된 모든 모션 클립(JSON)의 X좌표를 일괄 좌우반전한다.
사용자 요청(2026-08-14): "모든거 미디어파이프 좌우반전해서 해".

이 폴더는 git으로 추적되고 있어서(hyoseon/unity/SignAvatar/Assets/StreamingAssets/MotionLibrary/),
문제가 생기면 `git checkout -- <경로>`로 전체를 되돌릴 수 있다 -- 그래서 별도 폴더에 복사하지 않고
in-place로 덮어쓴다.

주의: 이미 이번 세션에서 X축 반전을 적용한 3개 글로스(사람/병원/가다, mirror_x_word_only.py로
생성)는 건너뛴다 -- 다시 반전하면 원래대로(반전 취소) 돌아가 버리기 때문.
"""
from __future__ import annotations

import json
from pathlib import Path

TARGET_DIR = Path(__file__).parent.parent / "unity" / "SignAvatar" / "Assets" / "StreamingAssets" / "MotionLibrary"
ALREADY_MIRRORED = {"사람.json", "병원.json", "가다.json"}


def mirror_x_inplace(points: list[float]) -> None:
    for i in range(0, len(points), 3):
        points[i] = -points[i]


def main() -> None:
    json_files = sorted(TARGET_DIR.glob("*.json"))
    total = len(json_files)
    mirrored = 0
    skipped = 0

    for i, path in enumerate(json_files):
        if path.name in ALREADY_MIRRORED:
            skipped += 1
            continue

        data = json.load(open(path, encoding="utf-8"))
        for frame in data.get("frames", []):
            mirror_x_inplace(frame["points"])

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        mirrored += 1

        if (i + 1) % 300 == 0:
            print(f"진행: {i + 1}/{total}")

    print(f"완료: {mirrored}개 반전, {skipped}개 건너뜀(이미 반전됨), 총 {total}개")


if __name__ == "__main__":
    main()
