"""모션 라이브러리(hyoseon/motion_library/<gloss_id>.json)의 54점 좌표를 2D 스켈레톤
GIF로 렌더링한다. Unity 없이 원본 랜드마크 좌표 자체가 말이 되는지 빠르게 확인하기 위한
디버깅 도구 -- 이 컴퓨터에는 AIHub 원본 영상(.mp4)이 없어서(VM 전용) 대신 이미 추출된
모션 라이브러리 좌표를 직접 그린다.

사용:
    python visualize_gloss_sequence.py 여기 지하철 가다 도착
    python visualize_gloss_sequence.py 여기 지하철 가다 도착 --out sentence.gif
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from config import MOTION_LIBRARY_DIR

# 54점 인덱스 (LandmarkRetargeter.cs와 동일한 레이아웃)
NOSE, NECK, L_SHOULDER, R_SHOULDER = 0, 1, 2, 3
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 4, 5, 6, 7
L_EYE, R_EYE, L_EAR, R_EAR = 8, 9, 10, 11
L_HAND, R_HAND = 12, 33

BODY_BONES = [
    (NOSE, NECK), (NECK, L_SHOULDER), (NECK, R_SHOULDER),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_WRIST, L_HAND), (R_WRIST, R_HAND),  # 팔목 -> 손 랜드마크 시작점(=손목) 연결
]

FINGER_CHAINS = [
    [0, 1, 2, 3, 4],       # thumb
    [0, 5, 6, 7, 8],       # index
    [0, 9, 10, 11, 12],    # middle
    [0, 13, 14, 15, 16],   # ring
    [0, 17, 18, 19, 20],   # little
]


def hand_bones(hand_base: int) -> list[tuple[int, int]]:
    bones = []
    for chain in FINGER_CHAINS:
        for a, b in zip(chain[:-1], chain[1:]):
            bones.append((hand_base + a, hand_base + b))
    return bones


L_HAND_BONES = hand_bones(L_HAND)
R_HAND_BONES = hand_bones(R_HAND)
ALL_BONES = BODY_BONES + L_HAND_BONES + R_HAND_BONES
# 몸/왼손/오른손을 색으로 확실히 구분 (기본 색 순환을 쓰면 본마다 색이 달라져서
# 어느 점이 어느 손에 속하는지 구별이 안 됨 -- 손이 몸통에서 떨어져 보이는지
# 확인하려면 이 구분이 핵심).
BONE_COLORS = (
    ["black"] * len(BODY_BONES)
    + ["tab:blue"] * len(L_HAND_BONES)
    + ["tab:red"] * len(R_HAND_BONES)
)


def load_clip(gloss_id: str, motion_dir: Path = MOTION_LIBRARY_DIR) -> tuple[np.ndarray, float]:
    path = motion_dir / f"{gloss_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"모션 라이브러리에 없음: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    frames = np.array([fr["points"] for fr in data["frames"]], dtype=np.float32)  # (T, 162)
    return frames.reshape(-1, 54, 3), float(data.get("fps", 30.0))


def build_sequence(gloss_ids: list[str], motion_dir: Path = MOTION_LIBRARY_DIR) -> tuple[np.ndarray, float, list[tuple[int, str]]]:
    """여러 gloss 클립을 순서대로 이어붙인다. (frames, fps, [(첫 프레임 인덱스, gloss_id), ...])"""
    all_frames = []
    fps = 30.0
    markers = []
    cursor = 0
    for gloss_id in gloss_ids:
        clip, clip_fps = load_clip(gloss_id, motion_dir)
        fps = clip_fps  # 마지막 클립 fps 기준 (보통 다 30)
        markers.append((cursor, gloss_id))
        all_frames.append(clip)
        cursor += clip.shape[0]
    return np.concatenate(all_frames, axis=0), fps, markers


def make_gif(gloss_ids: list[str], out_path: Path, motion_dir: Path = MOTION_LIBRARY_DIR) -> None:
    frames, fps, markers = build_sequence(gloss_ids, motion_dir)
    T = frames.shape[0]
    print(f"{len(gloss_ids)}개 gloss, 총 {T}프레임, fps={fps}")

    # 축 범위를 전체 시퀀스 기준으로 고정 (프레임마다 확대/축소되면 비교하기 어려움)
    finite = frames[np.isfinite(frames)]
    xs, ys = frames[..., 0], frames[..., 1]
    x_min, x_max = np.nanmin(xs), np.nanmax(xs)
    y_min, y_max = np.nanmin(ys), np.nanmax(ys)
    pad = 0.2
    x_min, x_max = x_min - pad, x_max + pad
    y_min, y_max = y_min - pad, y_max + pad

    fig, ax = plt.subplots(figsize=(5, 6))
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.set_title("")

    lines = [ax.plot([], [], "o-", lw=2, ms=3, color=c)[0] for c in BONE_COLORS]
    # 손목 점(몸통 L_WRIST/R_WRIST, 손 자체의 wrist=로컬 0번)을 큰 검정 테두리 마커로 강조 --
    # 팔꿈치와 헷갈려서 오판했던 것(2026-08-13) 재발 방지.
    wrist_marker = ax.plot([], [], "s", ms=12, mfc="none", mec="lime", mew=2, zorder=5)[0]
    label = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=14)

    gloss_for_frame = []
    gi = 0
    for i in range(T):
        while gi + 1 < len(markers) and i >= markers[gi + 1][0]:
            gi += 1
        gloss_for_frame.append(markers[gi][1])

    def update(i: int):
        pts = frames[i]  # (54,3)
        for line, (a, b) in zip(lines, ALL_BONES):
            pa, pb = pts[a], pts[b]
            if np.any(np.isnan(pa)) or np.any(np.isnan(pb)):
                line.set_data([], [])
            else:
                line.set_data([pa[0], pb[0]], [pa[1], pb[1]])
        wrist_pts = pts[[L_WRIST, R_WRIST, L_HAND, R_HAND]]
        wrist_pts = wrist_pts[~np.any(np.isnan(wrist_pts), axis=-1)]
        wrist_marker.set_data(wrist_pts[:, 0], wrist_pts[:, 1])
        label.set_text(f"{gloss_for_frame[i]}  ({i+1}/{T})")
        return lines + [wrist_marker, label]

    anim = FuncAnimation(fig, update, frames=T, interval=1000 / fps, blit=True)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"저장 완료: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="모션 라이브러리 gloss 시퀀스를 2D GIF로 렌더링")
    parser.add_argument("gloss_ids", nargs="+", help="순서대로 이어붙일 gloss_id 목록")
    parser.add_argument("--out", default="sentence.gif", help="출력 GIF 경로")
    parser.add_argument("--motion-dir", default=None, help="모션 라이브러리 폴더 (기본: hyoseon/motion_library)")
    args = parser.parse_args()

    motion_dir = Path(args.motion_dir) if args.motion_dir else MOTION_LIBRARY_DIR
    make_gif(args.gloss_ids, Path(args.out), motion_dir)


if __name__ == "__main__":
    main()
