"""AIHub 코퍼스(recognize/hand2/data/landmarks_aihub + aihub_morpheme)에서
모션 라이브러리를 만든다. 이미 랜드마크가 추출되어 있으므로 MediaPipe를 다시
돌리지 않고 npz의 블록A(0:162)만 슬라이스한다.

정책 (2026-08-12 결정): AIHub는 gloss_id의 숫자 접미사를 뗀 "기본형 단어"로만
라벨링돼 있어(예: 박물관1 -> 박물관), 다음 단어만 AIHub로 교체한다:
    박물관1, 표1, 아이1, 학교1, 아직1, 가족2, 바꾸다2
나머지는 AIHub 쪽 의미가 다르거나(나이:3살 -- AIHub엔 "나이"만 있고 "3살" 합성
표현이 없음) AIHub에 아예 없어서(후배1, 공짜2) NIKL 소스를 그대로 유지한다.

실행: conda activate hand2 후 이 스크립트를 build_motion_library.py 다음에 실행
(NIKL로 먼저 10개를 만들어 둔 상태에서, 이 스크립트가 7개만 덮어쓴다).
"""
from __future__ import annotations

import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from config import AIHUB_LANDMARK_DIR, AIHUB_MORPHEME_DIR, MOTION_LIBRARY_DIR
from build_motion_library import safe_filename, to_unity_space, gesture_frame_range

# gloss_id -> AIHub 기본형 단어. 이 목록에 있는 것만 AIHub로 교체한다.
AIHUB_OVERRIDE = {
    "박물관1": "박물관",
    "표1": "표",
    "아이1": "아이",
    "학교1": "학교",
    "아직1": "아직",
    "가족2": "가족",
    "바꾸다2": "바꾸다",
}


def find_candidates(base_word: str, f_file_list: Path) -> list[str]:
    """base_word를 정확히 포함하는 F뷰 morpheme 파일 경로 목록 (16코어 병렬 grep)."""
    proc = subprocess.run(
        ["xargs", "-P", "16", "-n", "500", "grep", "-l", f'"name": "{base_word}"'],
        stdin=open(f_file_list, "r", encoding="utf-8"),
        capture_output=True,
        text=True,
        cwd=str(AIHUB_MORPHEME_DIR),
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def video_id_from_morpheme_path(morpheme_path: str) -> str:
    """'./10/NIA_SL_SEN0093_REAL10_F_morpheme.json' -> 'NIA_SL_SEN0093_REAL10_F'"""
    name = Path(morpheme_path).name
    return re.sub(r"_morpheme\.json$", "", name)


def build_clip_for_gloss(gloss_id: str, base_word: str, candidates: list[str]) -> dict | None:
    for cand in candidates:
        cand_path = AIHUB_MORPHEME_DIR / cand.lstrip("./")
        with open(cand_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        segment = next(
            (seg for seg in data["data"] if any(a.get("name") == base_word for a in seg.get("attributes", []))),
            None,
        )
        if segment is None:
            continue

        video_id = video_id_from_morpheme_path(cand)
        npz_path = AIHUB_LANDMARK_DIR / f"{video_id}.npz"
        if not npz_path.exists():
            continue

        npz = np.load(npz_path)
        features = npz["features"]  # (T, 545)
        fps = float(npz["fps"])
        total_frames = features.shape[0]

        block_a = features[:, 0:162].reshape(total_frames, 54, 3)

        start_f, end_f = gesture_frame_range(segment["start"], segment["end"], fps, total_frames)
        frames = []
        for i in range(start_f, end_f):
            pts = to_unity_space(block_a[i])
            frames.append({"points": pts.reshape(-1).astype(float).tolist()})

        print(f"  {gloss_id} <- {video_id} ({base_word}, {len(frames)}프레임, {segment['start']:.2f}~{segment['end']:.2f}s)")
        return {"gloss_id": gloss_id, "fps": fps, "frames": frames}

    print(f"  {gloss_id}: 후보 {len(candidates)}개 중 유효한 세그먼트를 못 찾음")
    return None


def main() -> None:
    f_file_list = Path("/tmp/f_files.txt")
    if not f_file_list.exists():
        raise FileNotFoundError(
            f"{f_file_list} 없음 -- 먼저 F뷰 파일 목록을 만들어야 한다: "
            "find <morpheme_root> -name '*_F_morpheme.json' > /tmp/f_files.txt"
        )

    print(f"AIHub 교체 대상 {len(AIHUB_OVERRIDE)}개 단어, 후보 검색 중 (16코어 병렬)...\n")

    candidates_by_gloss: dict[str, list[str]] = {}
    for gloss_id, base_word in AIHUB_OVERRIDE.items():
        cands = find_candidates(base_word, f_file_list)
        candidates_by_gloss[gloss_id] = cands
        print(f"  {gloss_id} ({base_word}): 후보 {len(cands)}개")

    print("\n클립 생성 중 (16코어 병렬)...\n")
    results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=16) as pool:
        futures = {
            pool.submit(build_clip_for_gloss, gloss_id, base_word, candidates_by_gloss[gloss_id]): gloss_id
            for gloss_id, base_word in AIHUB_OVERRIDE.items()
        }
        for future in futures:
            gloss_id = futures[future]
            clip = future.result()
            if clip is not None:
                results[gloss_id] = clip

    print(f"\n{len(results)}/{len(AIHUB_OVERRIDE)}개 AIHub 클립 생성, 저장 중 -> {MOTION_LIBRARY_DIR}")
    for gloss_id, clip in results.items():
        out_path = MOTION_LIBRARY_DIR / f"{safe_filename(gloss_id)}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(clip, f, ensure_ascii=False)
        print(f"  저장: {out_path.name} (덮어씀, AIHub 소스)")

    skipped = set(AIHUB_OVERRIDE) - set(results)
    if skipped:
        print(f"\nAIHub로 못 바꾼 gloss (NIKL 버전 유지됨): {sorted(skipped)}")

    print("\n완료")


if __name__ == "__main__":
    main()
