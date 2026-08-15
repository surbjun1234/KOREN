"""AI Hub SEN keypoint(수어 영상/1.Training 안의 [라벨]NN_real_sen_keypoint.zip 전부,
filter_openpose_keypoints.py로 미리 걸러둔 것)에서 커버되는 모든 글로스를 개별 클립으로
뽑아 글로스 색인 모션 라이브러리를 만든다. 목표는 "글로스 나열 -> 아바타": 문장 하나를
미리 정해서 재생하는 게 아니라, 어떤 gloss_sequence가 와도 각 gloss_id.json을 찾아
이어 재생할 수 있게 라이브러리 자체를 넓히는 것.

build_motion_library.py(MediaPipe, NIKL 문장용)와 같은 패턴: 문장들을 훑으면서 각
글로스가 처음 등장했을 때만 그 구간을 저장하고, 이미 확보한 글로스는 건너뛴다
(SEN 코퍼스는 원래 934어휘 전체를 커버하도록 구성돼 있어서 -- filter_openpose_keypoints.py
주석 참고 -- 이 934개에 가깝게 다 모일 것으로 예상).

좌표 변환/BODY25 매핑 등은 build_motion_library_openpose.py와 완전히 동일(그 모듈의
헬퍼를 그대로 import해서 재사용, 로직 중복 없음).

병렬화: --shard-index/--shard-count로 영상 목록을 나눠 여러 프로세스가 동시에 처리한다
(aihub_stream.py와 같은 샤딩 패턴). "이미 확보한 글로스" 판단은 프로세스 간 공유메모리가
없어서 인메모리 dict 대신 OUT_DIR에 그 gloss_id.json이 이미 있는지 파일 존재 여부로
검사한다 -- 완벽한 동시성 보장은 아니라서(같은 글로스를 여러 샤드가 동시에 처음 발견하면
드물게 중복 작업이 일어날 수 있음) 매 글로스 한 번씩만 뽑는다는 보장은 없지만, 그 자체는
결과물 품질에 영향 없다(둘 다 유효한 녹화라 어느 쪽이 남아도 상관없음).
**하지만 실제로 겪은 문제**: 처음엔 최종 경로에 바로 `open(path, "w")`로 썼는데, 두
샤드가 정말로 동시에 같은 gloss_id를 처음 발견하면 두 프로세스의 write()가 파일 하나에
겹쳐써져서 JSON이 깨짐(2026-08-15, 318개 중 17개가 "Extra data"/"Expecting value" 파싱
에러로 깨진 채 만들어진 걸 뒤늦게 발견 -- Unity에서 그 글로스만 "모션 클립 없음"으로
나옴). 그래서 임시 파일에 먼저 쓰고 `os.replace()`(원자적 교체)로 최종 경로에 덮어쓰는
방식으로 고침 -- 두 프로세스가 경합해도 마지막에 replace한 쪽의 완전한 내용만 남고 섞이지
않는다. taskset 코어고정은 쓰지 않는다(aihub_download_and_extract.py 실측: 분당 78->57개,
27% 느려짐 확인된 바 있어 금지).

사용법(VM, recognize/hand2/에서):
    python -m tools.build_gloss_library_openpose [--limit N]                 # 단일 프로세스
    python -m tools.build_gloss_library_openpose --shard-index 0 --shard-count 16  # 샤드 1개
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.preprocess.aihub_parse import find_morpheme_json, load_aihub_sentence
from tools.build_motion_library_openpose import (
    FPS,
    _frame_index_range,
    _iter_frame_files,
    load_frame,
    safe_filename,
)

REPO_ROOT = Path(__file__).resolve().parents[3]  # tools -> hand2 -> recognize -> KOREN
FILTERED_DIR = Path("/tmp/keypoints_openpose_filtered")
MORPHEME_DIR = REPO_ROOT / "recognize" / "hand2" / "data" / "aihub_morpheme"
OUT_DIR = REPO_ROOT / "hyoseon" / "motion_library_openpose"


def extract_clip_frames(frame_files: list, start: float, end: float) -> list[dict]:
    start_f, end_f = _frame_index_range(start, end, FPS, len(frame_files))
    frames = []
    for name, data in frame_files[start_f:end_f]:
        pts = load_frame(data)
        if pts is None:
            continue
        frames.append({"points": [c for p in pts for c in p]})
    return frames


def _has_gloss(gid: str) -> bool:
    return (OUT_DIR / f"{safe_filename(gid)}.json").exists()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="테스트용: 이 프로세스가 N개 새로 저장하면 중단")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_stems = sorted({f.stem for f in FILTERED_DIR.glob("*_REAL01_F.zip")})
    stems = all_stems[args.shard_index::args.shard_count]
    tag = f"[샤드 {args.shard_index}/{args.shard_count}]"
    print(f"{tag} 소스 영상(REAL01) 전체 {len(all_stems)}개 중 {len(stems)}개 담당")

    saved_here = 0
    no_morpheme = 0
    for vi, stem in enumerate(stems):
        morpheme_path = find_morpheme_json(MORPHEME_DIR, stem)
        if morpheme_path is None:
            no_morpheme += 1
            continue
        rec = load_aihub_sentence(morpheme_path)
        if rec is None:
            continue

        new_glosses = [g for g in rec["glosses"] if not _has_gloss(g["gloss_id"])]
        if not new_glosses:
            continue  # 이 문장 안 글로스가 전부 이미 확보됨 -- zip 안 열어도 됨

        zip_path = FILTERED_DIR / f"{stem}.zip"
        if not zip_path.exists():
            continue
        frame_files = _iter_frame_files(zip_path, stem)
        if not frame_files:
            continue

        seen_in_sentence: set[str] = set()
        for g in new_glosses:
            gid = g["gloss_id"]
            if gid in seen_in_sentence or _has_gloss(gid):
                continue
            frames = extract_clip_frames(frame_files, g["start"], g["end"])
            if not frames:
                continue
            out_path = OUT_DIR / f"{safe_filename(gid)}.json"
            # 임시 파일에 먼저 쓰고 원자적으로 교체 -- 여러 샤드가 같은 gloss_id를 동시에
            # 처음 발견해도 파일 내용이 섞여서 깨지는 일이 없다(자세한 배경은 위 모듈
            # docstring 참고).
            tmp_path = OUT_DIR / f"{safe_filename(gid)}.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump({"gloss_id": gid, "fps": FPS, "frames": frames}, f, ensure_ascii=False)
            os.replace(tmp_path, out_path)
            seen_in_sentence.add(gid)
            saved_here += 1

        if saved_here and saved_here % 50 == 0:
            print(f"{tag} 진행: 이 프로세스가 {saved_here}개 저장 (영상 {vi + 1}/{len(stems)}, 지금: {stem})")

        if args.limit and saved_here >= args.limit:
            print(f"{tag} --limit {args.limit} 도달, 중단")
            break

    print(f"{tag} 완료: 이 프로세스가 {saved_here}개 저장 (형태소 라벨 없어서 건너뛴 영상 {no_morpheme}개)")


if __name__ == "__main__":
    main()
