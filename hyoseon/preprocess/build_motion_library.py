"""수어글로스 -> 3D 아바타 모션 라이브러리 빌더.

NIKL 예시/ 3문장(11개 gloss, recognize 인식기가 이미 검증한 어휘와 동일)에서
각 gloss 구간의 랜드마크를 잘라 hyoseon/motion_library/<gloss_id>.json 으로 저장한다.

본 회전을 여기서 계산하지 않는 이유: 로컬 본 회전은 아바타(.vrm)의 T포즈 방향을 알아야
계산할 수 있는데, 이 스크립트는 .vrm을 열지 않는다. 대신 정규화된 관절 "위치"만 굽고,
위치->회전 변환은 실제 리그를 가진 Unity 쪽(LandmarkRetargeter.cs)에서 수행한다.

실행 위치: recognize/hand2의 conda env(hand2)에 mediapipe 등 의존성이 갖춰져 있으므로
그 환경에서 실행한다. 예:
    conda activate hand2
    python hyoseon/preprocess/build_motion_library.py

AIHub 코퍼스(recognize/hand2/data/landmarks_aihub)는 이번 MVP 범위에서는 쓰지 않는다
(/grill-me 인터뷰 Q10: 소규모 NIKL 3문장으로 먼저 검증). AIHub 확장은 이 스크립트가
검증된 뒤 별도로 진행한다.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from config import EXAMPLE_DIR, MOTION_LIBRARY_DIR

# recognize/hand2/src를 패키지로 import하기 위해 hand2 루트를 sys.path에 추가한다.
_HAND2_ROOT = Path(__file__).resolve().parents[2] / "recognize" / "hand2"
if str(_HAND2_ROOT) not in sys.path:
    sys.path.insert(0, str(_HAND2_ROOT))

from src.preprocess.landmarks import TasksLandmarker, extract_video  # noqa: E402
from src.preprocess.normalize import normalize_sequence, NormalizedSequence  # noqa: E402


def safe_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", name)


def to_unity_space(xyz: np.ndarray) -> np.ndarray:
    """MediaPipe 좌표(x right, y down, z: 카메라에 가까울수록 음수) ->
    Unity 좌표(x right, y up, z: 카메라/화면 앞쪽일수록 양수).

    y는 뒤집어야 하고(down->up), z도 뒤집어야 한다 -- 그대로 두면(x,-y,z) 카메라 쪽으로
    튀어나온(=몸 앞쪽) 동작이 아바타 기준 뒤쪽으로 들어가 버린다(실제 확인된 증상:
    "손이 몸 뒤에서 움직이는 것처럼 보인다"). 그래서 (x, -y, -z)로 변환한다.
    """
    out = xyz.copy()
    out[..., 1] = -out[..., 1]
    out[..., 2] = -out[..., 2]
    return out


def build_frame_points(seq: NormalizedSequence, frame_idx: int) -> list[float]:
    """한 프레임의 54점(body12 + l_hand21 + r_hand21) -> 길이 162 flat 리스트, Unity 좌표계."""
    body = to_unity_space(seq.body_xyz[frame_idx])       # (12,3)
    l_hand = to_unity_space(seq.l_hand_xyz[frame_idx])    # (21,3)
    r_hand = to_unity_space(seq.r_hand_xyz[frame_idx])    # (21,3)
    points = np.concatenate([body, l_hand, r_hand], axis=0)  # (54,3)
    return points.reshape(-1).astype(float).tolist()


def gesture_frame_range(start_sec: float, end_sec: float, fps: float, total_frames: int) -> tuple[int, int]:
    start_f = max(0, int(round(start_sec * fps)))
    end_f = min(total_frames, int(round(end_sec * fps)))
    if end_f <= start_f:
        end_f = min(total_frames, start_f + 1)
    return start_f, end_f


def process_sentence(json_path: Path, library: dict[str, dict]) -> None:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    video_path = json_path.parent / f'{data["vido_file_nm"]}.mp4'
    if not video_path.exists():
        print(f"  영상 없음, 건너뜀: {video_path.name}")
        return

    fps = float(data.get("potogrf", {}).get("fps", 30.0))
    dominant = "left" if data.get("potogrf", {}).get("sl_speaker_hand") == "left_handed" else "right"

    print(f"  랜드마크 추출 중: {video_path.name} (fps={fps})")
    with TasksLandmarker(fps=fps) as landmarker:
        frames = extract_video(video_path, fps=fps, landmarker=landmarker)

    seq = normalize_sequence(frames, dominant_hand=dominant)
    total_frames = seq.body_xyz.shape[0]

    for gesture in data["sign_script"]["sign_gestures_strong"]:
        gloss_id = gesture["gloss_id"]
        start_f, end_f = gesture_frame_range(gesture["start"], gesture["end"], fps, total_frames)

        clip_frames = [{"points": build_frame_points(seq, i)} for i in range(start_f, end_f)]

        if gloss_id in library:
            print(f"    {gloss_id}: 이미 있음 (다른 문장에서 추출됨), 유지")
            continue

        library[gloss_id] = {"gloss_id": gloss_id, "fps": fps, "frames": clip_frames}
        print(f"    {gloss_id}: {len(clip_frames)}프레임 ({gesture['start']:.2f}~{gesture['end']:.2f}s)")


def main() -> None:
    json_files = sorted(EXAMPLE_DIR.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"{EXAMPLE_DIR}에 JSON 파일이 없다.")

    print(f"NIKL 예시 문장 {len(json_files)}개 처리 시작\n")

    library: dict[str, dict] = {}
    for json_path in json_files:
        print(f"[{json_path.name}]")
        process_sentence(json_path, library)

    print(f"\n총 {len(library)}개 gloss 모션 클립 생성, 저장 중 -> {MOTION_LIBRARY_DIR}")
    for gloss_id, clip in library.items():
        out_path = MOTION_LIBRARY_DIR / f"{safe_filename(gloss_id)}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(clip, f, ensure_ascii=False)
        print(f"  저장: {out_path.name}")

    print("\n완료")


if __name__ == "__main__":
    main()
