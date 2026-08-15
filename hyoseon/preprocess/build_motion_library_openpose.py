"""AI Hub 공식 OpenPose 3D keypoint(pose_keypoints_3d/hand_left/right_keypoints_3d)에서
글로스 모션 클립을 만든다 (MediaPipe 대신 OpenPose를 데이터 소스로 사용). WORD 단독 녹화
keypoint 라벨은 아직 VM에 없어서(2026-08-14), 이미 받아둔 SEN keypoint에서 같은 글로스가
포함된 문장을 찾아 그 구간만 잘라 쓴다(SEN-cut, WORDS 딕셔너리 주석 참고).

좌표계 실측(recognize/hand2/data/_openpose_check/extracted/01/NIA_SL_SEN0001_REAL01_F 샘플,
2026-08-14): OpenPose 3D는 카메라 원점 기준 절대 좌표(mm 단위, 예: z~2300~2400)이고
x는 이미지 좌표와 같은 방향(오른쪽 +), y는 아래로 +(이미지 좌표계), z는 카메라에서
멀어질수록 +. MediaPipe의 정규화 절차(normalize.py)는 z를 재센터링하지 않는데
(MediaPipe 자체 z가 이미 0 근처 상대값이라), OpenPose z는 절대값(~2300+)이라 그대로
어깨너비로 나누면 터무니없이 커진다 -- 그래서 이 스크립트는 x/y/z 전부 어깨중심으로
재센터링한 뒤 스케일한다(normalize.py의 z-재센터링 없음 규칙과 다름, 의도적).
그 다음 build_motion_library.py의 to_unity_space와 동일하게 (x, -y, -z) 변환한다
(y down->up, z: 카메라에서 멀수록 +였던 것 -> Unity 기준 화면 앞쪽(카메라 쪽)일수록 +
가 되도록 부호만 뒤집으면 됨 -- 카메라에서 먼 쪽(z 원래 +)이 Unity에서는 뒤쪽(-)이어야
하므로 동일한 부호 반전으로 충분).

몸 12점(body12) 매핑은 BODY_25 -> POSE_LANDMARK_NAMES 순서
(nose,neck,l_shoulder,r_shoulder,l_elbow,r_elbow,l_wrist,r_wrist,l_eye,r_eye,l_ear,r_ear):
compare_mediapipe_openpose.py에서 이미 실측된 BODY25_MAP = [0,1,5,2,6,3,7,4,16,15,18,17]을
그대로 재사용한다. 손 21점은 OpenPose와 MediaPipe가 같은 표준 토폴로지라 그대로 매칭.

프레임 폴더 입력 형식: <video_id>/<video_id>_%012d_keypoints.json (AI Hub 원본 그대로,
tools/filter_openpose_keypoints.py 출력도 이 파일들을 담은 zip).

출력: hyoseon/motion_library_sen_openpose/<gloss>.json (기존 motion_library_word_only/는
안 건드림 -- 데이터 소스 비교/롤백 가능하게 유지).
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

BODY25_MAP = [0, 1, 5, 2, 6, 3, 7, 4, 16, 15, 18, 17]
L_SHOULDER_I, R_SHOULDER_I = 2, 3  # body12 안에서의 인덱스 (재매핑 후)

OUT_DIR = Path(__file__).parent.parent / "motion_library_sen_openpose"

# WORD keypoint 라벨(사람/병원/가다)은 아직 VM에 없어서(2026-08-14, 사용자 결정:
# "그냥 있는거만 사용할게"), 이미 받아둔 SEN keypoint zip(11번, filter_openpose_keypoints.py로
# 필터링 완료)에서 같은 세 글로스가 포함된 문장을 찾아 그 구간만 잘라 쓴다. WORD 단독 녹화가
# 아니라 문장에서 자른(SEN-cut) 구간이라 앞뒤 문맥 영향이 있을 수 있음(#6 정책과 다름,
# OpenPose 데이터소스 전환 검증이 우선이라는 사용자 판단으로 이번엔 허용) -- 문장 안에서
# 그나마 대상 글로스가 맨 앞이고 문장이 짧은 것으로 선택:
#   NIA_SL_SEN0037 ["택시","기본","오천원"] (택시 기본요금 오천원 -- 사용자가 이 문장으로
#   테스트하기로 선택, 2026-08-14)
WORDS = {
    "택시": ("NIA_SL_SEN0037_REAL01_F", 1.707, 2.207),
    "기본": ("NIA_SL_SEN0037_REAL01_F", 2.367, 2.941),
    "오천원": ("NIA_SL_SEN0037_REAL01_F", 3.072, 3.986),
}

FPS = 30.0  # AI Hub 영상 표준 fps (build_motion_library_word_only.py와 동일 가정)


def safe_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", name)


def to_unity_space(pt: list[float]) -> list[float]:
    x, y, z = pt
    return [x, -y, -z]


def _chunk4(flat: list[float]) -> list[list[float]]:
    return [flat[i:i + 4] for i in range(0, len(flat), 4)]


def load_frame(json_bytes: bytes) -> list[list[float]] | None:
    """OpenPose keypoints json 1프레임 -> 54점(body12+lhand21+rhand21) xyz 리스트. 검출 실패면 None."""
    d = json.loads(json_bytes)
    people = d.get("people")
    if not people or "pose_keypoints_3d" not in people:
        return None
    pose = _chunk4(people["pose_keypoints_3d"])
    lhand = _chunk4(people["hand_left_keypoints_3d"])
    rhand = _chunk4(people["hand_right_keypoints_3d"])
    if len(pose) < 19 or len(lhand) < 21 or len(rhand) < 21:
        return None

    body12 = [pose[i][:3] for i in BODY25_MAP]
    l_sh, r_sh = body12[L_SHOULDER_I], body12[R_SHOULDER_I]
    center = [(l_sh[k] + r_sh[k]) / 2 for k in range(3)]
    width = ((l_sh[0] - r_sh[0]) ** 2 + (l_sh[1] - r_sh[1]) ** 2) ** 0.5
    if width < 1e-6:
        return None

    def norm_pt(p: list[float]) -> list[float]:
        return [(p[k] - center[k]) / width for k in range(3)]

    points = [norm_pt(p[:3]) for p in body12]
    points += [norm_pt(p[:3]) for p in lhand]
    points += [norm_pt(p[:3]) for p in rhand]
    return [to_unity_space(p) for p in points]


def _frame_index_range(start_sec: float, end_sec: float, fps: float, total: int) -> tuple[int, int]:
    start_f = max(0, int(round(start_sec * fps)))
    end_f = min(total, int(round(end_sec * fps)))
    if end_f <= start_f:
        end_f = min(total, start_f + 1)
    return start_f, end_f


def _iter_frame_files(source: Path, video_id: str) -> list[tuple[str, bytes]]:
    """source가 zip이면 zip 안의 <video_id>/*_keypoints.json을, 디렉토리면 그 안의
    *_keypoints.json 파일들을 (파일명, bytes) 리스트로 정렬 반환."""
    if source.is_dir() and source.suffix == ".zip":
        raise ValueError(source)
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as zf:
            names = sorted(n for n in zf.namelist() if n.endswith("_keypoints.json"))
            return [(n, zf.read(n)) for n in names]
    folder = source / video_id if (source / video_id).is_dir() else source
    files = sorted(folder.glob("*_keypoints.json"))
    return [(f.name, f.read_bytes()) for f in files]


def build_clip(source: Path, video_id: str, start: float, end: float) -> dict:
    frame_files = _iter_frame_files(source, video_id)
    if not frame_files:
        raise FileNotFoundError(f"{video_id}: keypoints json을 {source}에서 못 찾음")

    start_f, end_f = _frame_index_range(start, end, FPS, len(frame_files))
    frames = []
    for name, data in frame_files[start_f:end_f]:
        pts = load_frame(data)
        if pts is None:
            print(f"    {name}: 검출 실패(사람 없음), 건너뜀")
            continue
        frames.append({"points": [c for p in pts for c in p]})
    return {"fps": FPS, "frames": frames}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", type=Path, required=True,
                     help="영상별 <video_id>.zip들이 있거나 <video_id>/ 폴더들이 있는 디렉토리 "
                          "(tools/filter_openpose_keypoints.py 출력, /tmp/keypoints_openpose_filtered)")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    for word, (video_id, start, end) in WORDS.items():
        zip_path = args.source_dir / f"{video_id}.zip"
        dir_path = args.source_dir / video_id
        source = zip_path if zip_path.exists() else (args.source_dir if dir_path.exists() else None)
        if source is None:
            print(f"{word} ({video_id}): 소스 없음 (찾아본 곳: {zip_path}, {dir_path}) -- 건너뜀")
            continue

        print(f"{word} ({video_id}): {start}~{end}s 추출 중...")
        clip = build_clip(source, video_id, start, end)
        clip["gloss_id"] = word
        out_path = OUT_DIR / f"{safe_filename(word)}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(clip, f, ensure_ascii=False)
        print(f"  {word}: {len(clip['frames'])}프레임 -> {out_path}")

    print(f"\n완료 (출력: {OUT_DIR})")


if __name__ == "__main__":
    main()
