"""AIHub 코퍼스 전체(3천여 개 고유 단어)로 모션 라이브러리를 만든다.

11개 검증 어휘용 build_motion_library_aihub.py와 달리, AIHub morpheme 코퍼스에
등장하는 모든 고유 라벨을 gloss_id로 그대로 써서 라이브러리를 확장한다
(사용자 결정: "aihub 모든 데이터를 넣는거야").

1패스로 전체 F뷰 morpheme 파일(8만개)을 스캔해 word -> [(video_id, start, end), ...]
인덱스를 만들고, 단어마다 npz가 실제로 존재하는 첫 후보를 골라 16코어 병렬로 클립을 굽는다.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from config import AIHUB_LANDMARK_DIR, AIHUB_MORPHEME_DIR, MOTION_LIBRARY_DIR
from build_motion_library import safe_filename, to_unity_space, gesture_frame_range

F_FILE_LIST = Path("/tmp/f_files.txt")


def build_index() -> dict[str, list[tuple[str, float, float]]]:
    """word -> [(video_id, start, end), ...] (video_id = 'NIA_SL_SEN0093_REAL10_F' 형식)"""
    files = [line.strip() for line in F_FILE_LIST.read_text(encoding="utf-8").splitlines() if line.strip()]
    index: dict[str, list[tuple[str, float, float]]] = {}

    for fp in files:
        p = AIHUB_MORPHEME_DIR / fp.lstrip("./")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue  # 빈 파일 등 -- 약 21%가 여기 해당 (확인됨, 정상)

        video_id = p.name.removesuffix("_morpheme.json")
        for seg in data.get("data", []):
            for attr in seg.get("attributes", []):
                name = attr.get("name")
                if not name:
                    continue
                index.setdefault(name, []).append((video_id, seg["start"], seg["end"]))

    return index


def build_clip_for_word(word: str, candidates: list[tuple[str, float, float]]) -> dict | None:
    for video_id, start, end in candidates:
        npz_path = AIHUB_LANDMARK_DIR / f"{video_id}.npz"
        if not npz_path.exists():
            continue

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

        if len(frames) == 0:
            continue

        return {"gloss_id": word, "fps": fps, "frames": frames}

    return None


def main() -> None:
    print("1/2: 전체 morpheme 인덱스 구축 중 (8만 파일 스캔)...")
    index = build_index()
    print(f"고유 단어 {len(index)}개 발견\n")

    print("2/2: 클립 생성 중 (16코어 병렬)...")
    done = 0
    failed = []
    with ProcessPoolExecutor(max_workers=16) as pool:
        futures = {
            pool.submit(build_clip_for_word, word, candidates): word
            for word, candidates in index.items()
        }
        for future in futures:
            word = futures[future]
            clip = future.result()
            if clip is None:
                failed.append(word)
                continue

            out_path = MOTION_LIBRARY_DIR / f"{safe_filename(word)}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(clip, f, ensure_ascii=False)
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(index)}...")

    print(f"\n완료: {done}개 생성, {len(failed)}개 실패(후보 npz 전부 없음)")
    if failed:
        print("실패 예시:", failed[:20])


if __name__ == "__main__":
    main()
