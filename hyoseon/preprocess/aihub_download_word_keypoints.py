"""WORD keypoint zip(01~16, aihubshell -mode l -datasetkey 103 실측 filekey) 순서대로
하나씩 받아서 즉시 filter_openpose_keypoints로 우리 어휘(사람/병원/가다 포함 934개)만
걸러 저장하고 원본은 지운 뒤 다음으로 넘어간다 -- aihub_download_and_extract.py와 같은
"다운로드 1개씩 -> 처리 -> 삭제" 패턴, 청크 16개(총 160GB+)를 한꺼번에 안 쌓아두기 위함.

목표 3개 글로스(사람/병원/가다)의 필터링 결과가 /tmp/keypoints_openpose_filtered/에
전부 나타나면 그 즉시 남은 청크는 안 받고 중단한다 -- 어느 청크에 어느 단어가 들어있는지
미리 알 수 없어서(#6 참고: provider 번호는 실제 화자와 무관한 임의 업로드 청크) 순서대로
받아보는 수밖에 없지만, 3개 다 찾으면 그 이후 청크는 받을 필요 없음.

사용법(VM, hand2 conda env, recognize/hand2/에서):
    export AIHUB_APIKEY='...'
    nohup python -m tools.aihub_download_word_keypoints > /tmp/aihub_word_kp.log 2>&1 &
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AIHUBSHELL = REPO_ROOT / "aihubshell"
DL_DIR = REPO_ROOT / "data" / "_word_keypoint_dl"
STATE_LOG = REPO_ROOT / "data" / "_word_keypoint_download_state.log"
FILTERED_DIR = Path("/tmp/keypoints_openpose_filtered")
DATASET_KEY = "103"

# aihubshell -mode l -datasetkey 103 실측(2026-08-14): WORD keypoint 16청크.
WORD_KEYPOINT_FILEKEYS = [
    ("01", "39600"), ("02", "39602"), ("03", "39603"), ("04", "39604"),
    ("05", "39605"), ("06", "39606"), ("07", "39607"), ("08", "39608"),
    ("09", "39609"), ("10", "39610"), ("11", "39611"), ("12", "39612"),
    ("13", "39613"), ("14", "39614"), ("15", "39615"), ("16", "39616"),
]

TARGET_VIDEO_IDS = [
    "NIA_SL_WORD1242_REAL01_F",  # 사람
    "NIA_SL_WORD1496_REAL01_F",  # 병원
    "NIA_SL_WORD0943_REAL01_F",  # 가다
]


def _log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with STATE_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _completed_providers() -> set[str]:
    if not STATE_LOG.exists():
        return set()
    done = set()
    for line in STATE_LOG.read_text(encoding="utf-8").splitlines():
        if "완료, 원본 정리됨" in line and "provider " in line:
            done.add(line.split("provider ")[1].split()[0])
    return done


def _targets_found() -> list[str]:
    return [v for v in TARGET_VIDEO_IDS if (FILTERED_DIR / f"{v}.zip").exists()]


def _download(filekey: str, workdir: Path) -> Path:
    apikey = os.environ["AIHUB_APIKEY"]
    cmd = [str(AIHUBSHELL), "-mode", "d", "-datasetkey", DATASET_KEY, "-filekey", filekey, "-aihubapikey", apikey]
    subprocess.run(cmd, cwd=workdir, check=True)
    zips = list(workdir.rglob("*.zip"))
    if len(zips) != 1:
        raise RuntimeError(f"zip 1개 기대했는데 {len(zips)}개: {zips}")
    return zips[0]


def main() -> None:
    if "AIHUB_APIKEY" not in os.environ:
        raise SystemExit("환경변수 AIHUB_APIKEY 필요: export AIHUB_APIKEY='...'")

    from tools.filter_openpose_keypoints import process_zip

    DL_DIR.mkdir(parents=True, exist_ok=True)
    FILTERED_DIR.mkdir(parents=True, exist_ok=True)

    already = _targets_found()
    if len(already) == len(TARGET_VIDEO_IDS):
        _log(f"목표 3개 이미 다 있음({already}), 받을 필요 없음")
        return

    done = _completed_providers()
    if done:
        _log(f"재시작 감지: 이미 완료된 provider {sorted(done)} 건너뜀")

    for provider, filekey in WORD_KEYPOINT_FILEKEYS:
        if provider in done:
            continue
        workdir = DL_DIR / provider
        workdir.mkdir(parents=True, exist_ok=True)

        existing = list(workdir.rglob("*.zip"))
        if existing:
            zip_path = existing[0]
            _log(f"WORD keypoint provider {provider}: 이전 다운로드 zip 재사용 ({zip_path.stat().st_size / 1e9:.1f}GB)")
        else:
            _log(f"WORD keypoint provider {provider} (filekey={filekey}) 다운로드 시작")
            zip_path = _download(filekey, workdir)
            _log(f"WORD keypoint provider {provider} 다운로드 완료 ({zip_path.stat().st_size / 1e9:.1f}GB)")

        _log(f"WORD keypoint provider {provider} 필터링 시작")
        process_zip(zip_path)  # 어휘 밖 영상은 스킵, 통과분은 FILTERED_DIR에 저장, 원본 zip은 삭제됨
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)
        _log(f"WORD keypoint provider {provider} 완료, 원본 정리됨")

        found = _targets_found()
        if len(found) == len(TARGET_VIDEO_IDS):
            _log(f"목표 3개(사람/병원/가다) 전부 확보됨: {found} -- 나머지 청크는 안 받고 중단")
            return
        elif found:
            _log(f"진행 상황: {len(found)}/3 확보 ({found})")

    _log(f"16개 청크 다 받았는데 {_targets_found()}만 확보됨 -- 나머지는 못 찾음(WORD_ALL_DONE)")


if __name__ == "__main__":
    main()
