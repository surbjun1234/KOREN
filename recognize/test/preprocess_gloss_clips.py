"""
형태소(gloss)별 학습 데이터 생성 파이프라인.

영상 -> MediaPipe 랜드마크 -> 특징 벡터(좌표+각도+법선+거리+속도/가속도)
-> JSON의 gloss 타이밍(start/end)으로 구간 절단 -> 형태소별 클립 npz 저장.

트랜스포머 고립단어 인식(클립 1개 -> gloss 1개 분류) 학습에 바로 사용.

산출 구조
---------
preprocessed_gloss/
    clips/{영상ID}_{순번}_{view}.npz
        feat      (T, FEAT_DIM) float32   프레임별 특징 벡터
        nms       (T, 8)   int8           해당 구간 비수지 멀티핫
        conf      (T, BODY_N) float32     점별 검출 마스크
    manifest.csv                          클립 목록 + 라벨 (학습 인덱스)
    gloss_vocab.json                      gloss -> 클래스 id + 레이아웃

특징 벡터 구성 (프레임당, 순서대로 — 정확한 범위는 FEAT_LAYOUT 참조)
--------------------------------------------------------------------
  body 좌표     BODY_N점 x 3 (우세손21, 비우세손21, pose7) 어깨정규화
  face 좌표     FACE_N점 x 2 (눈썹20 + 입술40 + 턱5 + 코2)
  관절 각도     15개 x 2손 (arccos, 라디안)
  손바닥 법선   3 x 2손
  관계 거리     손목-손목, 손목-코 x2, 손목-어깨 x2
  속도/가속도   body xy 1차/2차 차분
"""

import os
import csv
import glob
import json
import argparse
import numpy as np

from preprocess_ksl_2025 import (
    extract_landmarks, build_features, segments, nms_multihot,
    NMS_CATEGORIES, HAND_N, POSE_N, FACE_N, BODY_N,
)

# [변경 이유] blank(전이/대기) 클래스: 글로스 사이·리드인·아웃트로 구간을
# 별도 클래스로 학습 -> 전이 윈도우가 실제 글로스로 오인(삽입 오류)되는
# 문제를 게이트 휴리스틱이 아닌 모델 수준에서 해결.
BLANK = "<blank>"

# ---------------------------------------------------------------------------
# body 배열 내 인덱스 (build_features 출력 레이아웃 기준)
# ---------------------------------------------------------------------------
DOM = 0            # 우세손 21점 시작
NON = HAND_N       # 비우세손 21점 시작 (21)
POSE0 = HAND_N * 2  # pose 시작 (42) — [nose, l_sh, r_sh, l_el, r_el, l_wr, r_wr]
IDX_NOSE = POSE0 + 0
IDX_L_SHOULDER = POSE0 + 1
IDX_R_SHOULDER = POSE0 + 2

# 특징 블록 차원 (상수에서 자동 계산 — 랜드마크 구성 변경 시 여기만 따라감)
BODY_DIM = BODY_N * 3
FACE_DIM = FACE_N * 2
ANG_DIM, NORMAL_DIM, REL_DIM = 30, 6, 5
# [변경 이유] 정적 수어(손모양 중심) 인식 강화: 손모양 전용 특징 34 x 2손.
# 손크기 정규화 거리/방향 기반이라 위치·거리·회전(손등)에 불변이고,
# 각도 체인보다 부분 가림에 강건 (한 점 오염이 전체로 번지지 않음).
SHAPE_DIM = 34 * 2
VEL_DIM = ACC_DIM = BODY_N * 2
DET_DIM = 2   # 우세/비우세 손 검출 플래그
FEAT_DIM = (BODY_DIM + FACE_DIM + ANG_DIM + NORMAL_DIM + REL_DIM
            + SHAPE_DIM + VEL_DIM + ACC_DIM + DET_DIM)

_o = 0
FEAT_LAYOUT = {}
for _name, _d in [("body_xyz", BODY_DIM), ("face_xy", FACE_DIM),
                  ("joint_angles", ANG_DIM), ("palm_normal", NORMAL_DIM),
                  ("rel_dist", REL_DIM), ("hand_shape", SHAPE_DIM),
                  ("velocity", VEL_DIM), ("acceleration", ACC_DIM),
                  ("det_flags", DET_DIM)]:
    FEAT_LAYOUT[_name] = [_o, _o + _d]
    _o += _d

# 손가락 관절 각도용 삼점 조합 (MediaPipe hand 로컬 인덱스)
FINGER_TRIPLES = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),        # 엄지
    (0, 5, 6), (5, 6, 7), (6, 7, 8),        # 검지
    (0, 9, 10), (9, 10, 11), (10, 11, 12),  # 중지
    (0, 13, 14), (13, 14, 15), (14, 15, 16),  # 약지
    (0, 17, 18), (17, 18, 19), (18, 19, 20),  # 소지
]


# ---------------------------------------------------------------------------
# 특징 계산
# ---------------------------------------------------------------------------
def joint_angles(hand, detected):
    """hand (T,21,3) -> (T,15) 관절 각도(라디안). 미검출 프레임은 0."""
    T = hand.shape[0]
    out = np.zeros((T, len(FINGER_TRIPLES)), np.float32)
    for k, (a, b, c) in enumerate(FINGER_TRIPLES):
        v1 = hand[:, a] - hand[:, b]
        v2 = hand[:, c] - hand[:, b]
        cos = (v1 * v2).sum(-1) / (
            np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
        out[:, k] = np.arccos(np.clip(cos, -1.0, 1.0))
    out[detected == 0] = 0.0
    return out


def palm_normal(hand, detected):
    """hand (T,21,3) -> (T,3) 손바닥 법선 (손목->검지MCP x 손목->소지MCP)."""
    v1 = hand[:, 5] - hand[:, 0]
    v2 = hand[:, 17] - hand[:, 0]
    n = np.cross(v1, v2)
    n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8)
    n = n.astype(np.float32)
    n[detected == 0] = 0.0
    return n


# 손모양 특징용 인덱스 (MediaPipe hand 로컬)
TIP_IDS = [4, 8, 12, 16, 20]     # 엄지~소지 손끝
MCP_IDS = [2, 5, 9, 13, 17]      # 각 손가락 뿌리


def hand_shape_features(hand, detected):
    """(T,21,3) -> (T,34) 손모양 전용 특징 (손크기 정규화).

    [변경 이유] 정적 수어는 손모양이 판별 신호인데 기존 표현(관절각 15)이
    빈약했음. 거리·방향 기반 특징은:
    - 손크기 정규화 -> 개인/카메라 거리 불변
    - 손바닥 좌표계 투영 -> 손등 방향(회전)에서도 손모양 보존
    - 점별 독립 거리 -> 일부 랜드마크 가림/노이즈가 전체를 오염시키지 않음

    구성: 손끝-손목 거리 5 + 손끝-손끝 전쌍 거리 10 + 인접 손가락 벌어짐 4
          + 손바닥 좌표계 손가락 방향 5x3 = 34
    """
    T = hand.shape[0]
    wrist = hand[:, 0]                                  # (T,3)
    mmcp = hand[:, 9]
    size = np.linalg.norm(mmcp - wrist, axis=-1, keepdims=True) + 1e-6  # (T,1)

    tips = hand[:, TIP_IDS]                             # (T,5,3)
    # 1) 손끝-손목 거리 5 (주먹/펴기 판별)
    d_tw = np.linalg.norm(tips - wrist[:, None], axis=-1) / size
    # 2) 손끝-손끝 전쌍 거리 10 (벌어짐/모으기/집기)
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    d_tt = np.stack([np.linalg.norm(tips[:, i] - tips[:, j], axis=-1)
                     for i, j in pairs], axis=-1) / size
    # 3) 인접 손가락 벌어짐 각도 4 (MCP->손끝 방향 간)
    fdir = tips - hand[:, MCP_IDS]                      # (T,5,3)
    fdir = fdir / (np.linalg.norm(fdir, axis=-1, keepdims=True) + 1e-8)
    spread = np.stack([
        np.arccos(np.clip((fdir[:, k] * fdir[:, k + 1]).sum(-1), -1, 1))
        for k in range(4)], axis=-1)
    # 4) 손바닥 좌표계 손가락 방향 15: 손등 자세에서도 불변인 손모양 표현
    v1 = hand[:, 5] - wrist
    v2 = hand[:, 17] - wrist
    n = np.cross(v1, v2)
    n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8)   # 손바닥 법선
    ax1 = mmcp - wrist
    ax1 = ax1 / (np.linalg.norm(ax1, axis=-1, keepdims=True) + 1e-8)
    ax2 = np.cross(n, ax1)                              # 손바닥 측방향
    tdir = tips - wrist[:, None]
    tdir = tdir / (np.linalg.norm(tdir, axis=-1, keepdims=True) + 1e-8)
    palm_dirs = np.stack([(tdir * ax1[:, None]).sum(-1),
                          (tdir * ax2[:, None]).sum(-1),
                          (tdir * n[:, None]).sum(-1)], axis=-1)  # (T,5,3)

    out = np.concatenate(
        [d_tw, d_tt, spread, palm_dirs.reshape(T, -1)], axis=-1).astype(np.float32)
    out[detected == 0] = 0.0
    return out


def relational_distances(body):
    """(T,53,3) -> (T,5) 정규화 좌표계 유클리드 거리 (xy 기준)."""
    dom_w = body[:, DOM + 0, :2]     # 우세손 손목
    non_w = body[:, NON + 0, :2]     # 비우세손 손목
    nose = body[:, IDX_NOSE, :2]
    l_sh = body[:, IDX_L_SHOULDER, :2]
    r_sh = body[:, IDX_R_SHOULDER, :2]

    def dist(a, b):
        return np.linalg.norm(a - b, axis=-1)

    return np.stack([
        dist(dom_w, non_w),
        dist(dom_w, nose), dist(non_w, nose),
        dist(dom_w, r_sh), dist(non_w, l_sh),
    ], axis=-1).astype(np.float32)


def build_frame_features(body, face_xy, conf):
    """문장 전체 (T,...) -> (T, 480) 특징 행렬."""
    T = body.shape[0]
    dom_det = conf[:, DOM]        # 우세손 검출 마스크
    non_det = conf[:, NON]

    coords_body = body.reshape(T, -1)                     # 159
    coords_face = face_xy.reshape(T, -1)                  # 68
    ang = np.concatenate([
        joint_angles(body[:, DOM:DOM + HAND_N], dom_det),
        joint_angles(body[:, NON:NON + HAND_N], non_det),
    ], axis=-1)                                           # 30
    normal = np.concatenate([
        palm_normal(body[:, DOM:DOM + HAND_N], dom_det),
        palm_normal(body[:, NON:NON + HAND_N], non_det),
    ], axis=-1)                                           # 6
    rel = relational_distances(body)                      # 5

    # 손모양 전용 특징 (정적 수어 판별 강화)
    shape = np.concatenate([
        hand_shape_features(body[:, DOM:DOM + HAND_N], dom_det),
        hand_shape_features(body[:, NON:NON + HAND_N], non_det),
    ], axis=-1)                                           # 68

    xy = body[..., :2].reshape(T, -1)
    vel = np.diff(xy, axis=0, prepend=xy[:1])
    acc = np.diff(vel, axis=0, prepend=vel[:1])

    # 손 검출 플래그 2차원: 모델이 "손 데이터 없음(겹침/이탈)"을 인지하게 함
    det_flags = np.stack([dom_det, non_det], axis=-1)     # (T,2)

    feat = np.concatenate(
        [coords_body, coords_face, ang, normal, rel, shape, vel, acc,
         det_flags], axis=-1)
    assert feat.shape[1] == FEAT_DIM, feat.shape
    return feat.astype(np.float32)


# ---------------------------------------------------------------------------
# 형태소별 절단 및 저장
# ---------------------------------------------------------------------------
def safe_name(gloss):
    """gloss_id를 파일명에 못 쓰는 문자 제거한 라벨 문자열로."""
    return "".join(ch if ch not in '\\/:*?"<>|' else "_" for ch in gloss)


def process_video(json_path, video_path, view, out_clip_dir, max_ctx=60):
    """영상 1개 -> 형태소별 클립 리스트(manifest 행들) 반환.

    [연속 인식용] 클립 = 이전 글로스 시작 ~ 현재 글로스 끝 (+소량 여유).
    뒤 글로스는 포함하지 않음 — 실시간 슬라이딩 윈도우에서 '현재 단어'는
    항상 윈도우 꼬리에 있으므로 학습 분포를 그에 맞춤.
    gloss_start/gloss_end(클립 내 상대 프레임)를 manifest에 기록해
    학습 시 윈도우 배치·압축에 사용.
    """
    with open(json_path, encoding="utf-8") as f:
        d = json.load(f)
    sid = d["id"]
    handedness = d["potogrf"]["sl_speaker_hand"]

    lh, rh, pose, face, det, fps, T = extract_landmarks(video_path)
    body, face_xy, conf, face_conf = build_features(
        lh, rh, pose, face, det, handedness)
    feat = build_frame_features(body, face_xy, conf)
    nms = nms_multihot(d["nms_script"], fps, T)

    strong = segments(d["sign_script"]["sign_gestures_strong"], fps, T)
    strong.sort(key=lambda s: s[0])

    rows = []
    for k, (a, b, gloss_id, express, src, tgt) in enumerate(strong):
        # 앞 문맥: 이전 글로스 시작부터 (첫 글로스는 리드인 12프레임)
        if k > 0:
            a2 = max(strong[k - 1][0] - 2, 0)
        else:
            a2 = max(a - 12, 0)
        a2 = max(a2, a - max_ctx)          # 문맥 상한 (파일 크기 억제)
        b2 = min(b + 2, T - 1)             # 뒤는 경계 여유 2프레임만
        gs, ge = a - a2, b - a2            # 클립 내 글로스 상대 위치
        clip_name = f"{sid}_{k:02d}_{view}.npz"
        np.savez_compressed(
            os.path.join(out_clip_dir, clip_name),
            feat=feat[a2:b2 + 1],
            nms=nms[a2:b2 + 1],
            conf=conf[a2:b2 + 1],
        )
        rows.append({
            "file": f"clips/{clip_name}",
            "gloss_id": gloss_id,
            "express": express,
            "direction_source": src,
            "direction_target": tgt,
            "n_frames": b2 - a2 + 1,
            "start_frame": a2,
            "end_frame": b2,
            "gloss_start": gs,
            "gloss_end": ge,
            "video_id": sid,
            "view": view,
            "handedness": handedness,
            "korean_text": d["krlgg_sntenc"]["koreanText"],
            "thema": d["krlgg_sntenc"]["thema"],
        })

    # ---- blank(전이/대기) 클립 생성 ----
    # 리드인(휴식+손올리기) / 글로스 간 전이 / 아웃트로(손내리기) 구간.
    # 어노테이션에 글로스 타이밍이 정확히 있으므로 그 여집합이 곧 blank 라벨.
    blank_regions = []
    if strong:
        first_a = strong[0][0]
        if first_a >= 6:
            blank_regions.append((0, first_a - 1, 0))            # 리드인
        for k in range(len(strong) - 1):
            ga, gb = strong[k][1] + 1, strong[k + 1][0] - 1
            if gb - ga + 1 >= 4:
                blank_regions.append((ga, gb, strong[k][0]))     # 글로스 간 전이
        last_b = strong[-1][1]
        if T - 1 - last_b >= 6:
            blank_regions.append((last_b + 1, T - 1, strong[-1][0]))  # 아웃트로
    for k, (ba, bb, ctx) in enumerate(blank_regions):
        a2 = max(min(ctx, ba) - 2, ba - max_ctx, 0)
        gs, ge = ba - a2, bb - a2
        clip_name = f"{sid}_B{k:02d}_{view}.npz"
        np.savez_compressed(
            os.path.join(out_clip_dir, clip_name),
            feat=feat[a2:bb + 1], nms=nms[a2:bb + 1], conf=conf[a2:bb + 1])
        rows.append({
            "file": f"clips/{clip_name}",
            "gloss_id": BLANK, "express": "x",
            "direction_source": "", "direction_target": "",
            "n_frames": bb - a2 + 1,
            "start_frame": a2, "end_frame": bb,
            "gloss_start": gs, "gloss_end": ge,
            "video_id": sid, "view": view, "handedness": handedness,
            "korean_text": d["krlgg_sntenc"]["koreanText"],
            "thema": d["krlgg_sntenc"]["thema"],
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="예시", help="원본 데이터 폴더")
    ap.add_argument("--out", default="preprocessed_gloss", help="출력 폴더")
    ap.add_argument("--views", default="C",
                    help="처리할 시점: C(정면), L, R 조합. 예: CLR")
    ap.add_argument("--max-ctx", type=int, default=60,
                    help="글로스 앞 문맥 최대 프레임 수")
    args = ap.parse_args()

    clip_dir = os.path.join(args.out, "clips")
    os.makedirs(clip_dir, exist_ok=True)

    view_suffix = {"C": "", "L": "_L", "R": "_R"}
    manifest = []
    for jp in sorted(glob.glob(os.path.join(args.src, "*.json"))):
        base = jp[:-5]
        for v in args.views:
            vp = base + view_suffix[v] + ".mp4"
            if not os.path.exists(vp):
                print(f"  경고: {vp} 없음, 건너뜀")
                continue
            rows = process_video(jp, vp, v, clip_dir, args.max_ctx)
            manifest.extend(rows)
            print(f"[{os.path.basename(base)}][{v}] 형태소 {len(rows)}개: "
                  f"{[r['gloss_id'] for r in rows]}")

    # manifest.csv
    keys = list(manifest[0].keys())
    with open(os.path.join(args.out, "manifest.csv"), "w",
              newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(manifest)

    # gloss 어휘 사전 (클래스 id 부여)
    vocab = sorted({r["gloss_id"] for r in manifest})
    vocab_map = {g: i for i, g in enumerate(vocab)}
    with open(os.path.join(args.out, "gloss_vocab.json"), "w",
              encoding="utf-8") as f:
        json.dump({"gloss_to_id": vocab_map,
                   "nms_categories": NMS_CATEGORIES,
                   "feat_dim": FEAT_DIM,
                   "feat_layout": FEAT_LAYOUT},
                  f, ensure_ascii=False, indent=2)

    print(f"\n총 클립 {len(manifest)}개, gloss 어휘 {len(vocab)}종 "
          f"-> {args.out}/ (clips/ + manifest.csv + gloss_vocab.json)")


if __name__ == "__main__":
    main()
