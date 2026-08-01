"""
실시간 연속 수어 인식 (웹캠 / 영상 파일).

[연속 수어 인식 개편]
- 손 올림/내림 세그멘테이션 제거 -> 슬라이딩 윈도우 상시 추론.
  최근 40프레임(30fps 기준 1.33s) 윈도우를 8프레임(0.27s) 간격으로 추론
  (80% overlap). 학습도 동일 분포(글로스 꼬리 정렬)로 맞춰져 있음.
- Temporal Smoothing: 런(run) 기반 피크 방출 — top-1 전환 시 직전 런의 최대
  확률로 판정 (1틱 런은 문턱 가산). 짧은 글로스 누락 방지.
- Collapse: 직전 출력과 같은 글로스는 재출력하지 않음 (윈도우 overlap 중복 제거).
  손이 사라지면 리셋되어 다음 문장에서 같은 단어 재출력 가능.
- 인식된 글로스 시퀀스를 계속 누적 -> 이후 LLM 번역 입력으로 사용.

[손등/겹침 검출 실패 대응]
- Holistic이 손을 놓치면 pose 손목 주변을 원본 해상도에서 크롭해
  단독 Hands 모델로 재검출 (hand rescue). 손등·작은 손 문제의 주 원인이
  다운스케일(640px) 처리이므로 원본 크롭이 효과적.
- 그래도 실패 시 hold-last(0.5s) -> det 플래그 0 (모델이 소실 인지).

사용 예
-------
  python realtime_infer.py                        # 웹캠 연속 인식
  python realtime_infer.py --record 박물관1        # 학습 클립 수집 (구간 캡처)
  python realtime_infer.py --source 예시/VXPAKOKS250392950.mp4 --no-display
"""

import argparse
import collections
import csv
import os
import time

import cv2
import numpy as np
import torch
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont

# [변경 이유] Holistic(legacy) -> MediaPipe Tasks API 마이그레이션.
# 랜드마커 생성/처리는 전처리와 공용인 TasksLandmarker로 통일
# (학습-추론 랜드마크 분포 일치 보장).
from preprocess_ksl_2025 import (
    build_features, FACE_SUBSET, BODY_N,
    TasksLandmarker, _model_path, _read_model_bytes)
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from preprocess_gloss_clips import build_frame_features, BLANK
from sign_transformer import load_checkpoint, resample_clip, T_FIXED

# 손 스켈레톤 그리기용 연결 상수 (21점 고정 위상).
# [변경 이유] mediapipe 신버전(0.10.30+)에서 레거시 mp.solutions API가
# 완전히 제거됨(AttributeError) -> 순수 시각화 용도라 값을 직접 하드코딩해
# mediapipe 버전과 무관하게 동작하도록 함.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # 엄지
    (0, 5), (5, 6), (6, 7), (7, 8),          # 검지
    (5, 9), (9, 10), (10, 11), (11, 12),     # 중지
    (9, 13), (13, 14), (14, 15), (15, 16),   # 약지
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # 소지 + 손바닥
]

TARGET_FPS = 30.0    # 학습 데이터 프레임레이트 (리샘플 목표)

# ---- 연속 인식 파라미터 ----
WIN_SEC = T_FIXED / TARGET_FPS      # 슬라이딩 윈도우 길이 (1.33s)
# [변경 이유] Tasks 기반 모델은 top-1 전환이 빨라(단어당 1~2틱) stride 8로는
# 짧은 글로스를 놓침(실측). 4프레임(~0.13s, 90% overlap)으로 축소.
INFER_EVERY = 4 / TARGET_FPS
MIN_WIN_SEC = 0.6                   # 이보다 짧은 버퍼는 추론 안 함
CONF_TH = 0.35                      # confidence 문턱 (스트릭 최대 확률 기준, 3영상 실측 조정)
MOTION_HOLD = 0.7                   # 움직임 감지 후 방출 게이트 유지 시간 (짧은 동작 대응)
# temporal smoothing은 런(run) 기반 피크 방출로 대체 (main 참조)
IDLE_RESET_SEC = 0.6                # 손 미검출 지속 시 collapse 상태 리셋

# ---- 구간 캡처 (--record 전용: 학습 데이터 수집) ----
ACTIVE_Y = 1.1
REST_SEC = 0.4
MIN_SEG_SEC = 0.2

HOLD_SEC = 0.5    # 손 겹침/손등 등 일시 미검출 시 마지막 위치 유지 시간


# ---------------------------------------------------------------------------
# 한글 오버레이 (cv2.putText는 한글 불가 -> PIL)
# ---------------------------------------------------------------------------
try:
    FONT_L = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 42)
    FONT_S = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 22)
except OSError:
    FONT_L = FONT_S = ImageFont.load_default()


def draw_korean(frame, lines):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    for text, xy, large, color in lines:
        d.text(xy, text, font=FONT_L if large else FONT_S, fill=color)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# 상체 골격 연결 (pose 원본 인덱스)
UPPER_BODY_LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
UPPER_BODY_PTS = [11, 12, 13, 14, 15, 16]


def draw_landmarks(frame, r):
    """모델 입력과 동일한 랜드마크 표시 (TasksResult 넘파이 배열 기반):
    손 42(스켈레톤) + 얼굴 서브셋(눈썹/눈/입술/턱코/홍채/볼) + 상체 6."""
    h, w = frame.shape[:2]
    for hand in (r.lh, r.rh):
        if hand is not None:
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame,
                         (int(hand[a, 0] * w), int(hand[a, 1] * h)),
                         (int(hand[b, 0] * w), int(hand[b, 1] * h)),
                         (0, 255, 0), 2)
            for p in hand:
                cv2.circle(frame, (int(p[0] * w), int(p[1] * h)), 3,
                           (0, 0, 255), -1)
    if r.face is not None:
        n_brow, n_eye, n_lips, n_jawnose = 20, 12, 40, 7
        for k, idx in enumerate(FACE_SUBSET):
            if idx >= len(r.face):
                continue
            p = r.face[idx]
            radius = 2
            if k < n_brow:
                color = (255, 200, 0)
            elif k < n_brow + n_eye:
                color = (255, 0, 180)
            elif k < n_brow + n_eye + n_lips:
                color = (0, 220, 255)
            elif k < n_brow + n_eye + n_lips + n_jawnose:
                color = (0, 255, 120)
            elif k < n_brow + n_eye + n_lips + n_jawnose + 2:
                color, radius = (0, 0, 255), 3
            else:
                color = (0, 140, 255)
            cv2.circle(frame, (int(p[0] * w), int(p[1] * h)), radius, color, -1)
    if r.pose is not None:
        for a, b in UPPER_BODY_LINKS:
            cv2.line(frame,
                     (int(r.pose[a, 0] * w), int(r.pose[a, 1] * h)),
                     (int(r.pose[b, 0] * w), int(r.pose[b, 1] * h)),
                     (255, 255, 255), 2)
        for i in UPPER_BODY_PTS:
            cv2.circle(frame, (int(r.pose[i, 0] * w), int(r.pose[i, 1] * h)),
                       5, (255, 0, 255), -1)
    return frame


# ---------------------------------------------------------------------------
# 손등/겹침 대응: pose 손목 주변 원본 해상도 크롭 재검출
# ---------------------------------------------------------------------------
class HandRescue:
    """랜드마커가 손을 놓친 프레임에서 pose 손목 주변을 원본 프레임에서
    크롭해 Tasks HandLandmarker(IMAGE 모드)로 재검출. 손등 자세는
    저해상도 처리에서 특히 잘 실패하므로 원본 해상도 크롭이 효과적.
    [변경 이유] legacy Hands -> Tasks HandLandmarker로 스택 통일."""

    # pose 인덱스: (손목, 팔꿈치)
    JOINTS = {"lh": (15, 13), "rh": (16, 14)}

    def __init__(self):
        # model_asset_buffer 사용 이유는 preprocess_ksl_2025._base_options 참조
        self.det = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(
                    model_asset_buffer=_read_model_bytes("hand")),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=1, min_hand_detection_confidence=0.35))

    def recover(self, frame_bgr, pose_arr, pose_vis, key):
        wi, ei = self.JOINTS[key]
        h, w = frame_bgr.shape[:2]
        if pose_vis is not None and pose_vis[wi] < 0.5:
            return None
        wrist, elbow = pose_arr[wi], pose_arr[ei]
        # 크롭 크기: 팔뚝 길이 기반 (손 크기 근사), 화면 크기로 클램프
        forearm = np.hypot((wrist[0] - elbow[0]) * w, (wrist[1] - elbow[1]) * h)
        side = int(np.clip(forearm * 1.6, 96, 420))
        cx, cy = int(wrist[0] * w), int(wrist[1] * h)
        x0, y0 = max(cx - side // 2, 0), max(cy - side // 2, 0)
        x1, y1 = min(x0 + side, w), min(y0 + side, h)
        if x1 - x0 < 40 or y1 - y0 < 40:
            return None
        rgb = np.ascontiguousarray(
            cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        res = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.hand_landmarks:
            return None
        lms = res.hand_landmarks[0]
        cw, ch = x1 - x0, y1 - y0
        out = np.array([((p.x * cw + x0) / w, (p.y * ch + y0) / h,
                         p.z * cw / w) for p in lms], np.float32)
        return out


# ---------------------------------------------------------------------------
# 타임스탬프 포함 랜드마크 버퍼 + 30fps 시간 리샘플
# ---------------------------------------------------------------------------
def _interp_time(arr, ts, grid):
    """arr (T,...) 를 ts(초) -> grid(초) 로 선형 보간."""
    T = arr.shape[0]
    flat = arr.reshape(T, -1)
    idx = np.searchsorted(ts, grid, side="right") - 1
    idx = np.clip(idx, 0, T - 2)
    t0, t1 = ts[idx], ts[idx + 1]
    w = ((grid - t0) / np.maximum(t1 - t0, 1e-6)).clip(0, 1)[:, None]
    out = (1 - w) * flat[idx] + w * flat[idx + 1]
    return out.reshape((len(grid),) + arr.shape[1:]).astype(np.float32)


class LandmarkBuffer:
    def __init__(self, smooth_alpha=0.6):
        self.t = []
        self.lh, self.rh, self.pose, self.face = [], [], [], []
        self.det = {k: [] for k in ("lh", "rh", "pose", "face")}
        self.alpha = smooth_alpha        # EMA 지터 억제 (1.0=끄기)
        self._ema = {}
        self._last = {}                  # hold-last용

    def _smooth(self, key, arr, detected):
        if not detected or self.alpha >= 1.0:
            self._ema.pop(key, None)
            return arr
        prev = self._ema.get(key)
        out = arr if prev is None else self.alpha * arr + (1 - self.alpha) * prev
        self._ema[key] = out
        return out

    def _hand_with_hold(self, key, arr, t):
        """arr: (21,3) 검출 좌표 또는 None. hold-last -> det 플래그 반환."""
        if arr is not None:
            out = self._smooth(key, arr, True)
            self._last[key] = (out, t)
            return out, 1
        last = self._last.get(key)
        if last is not None and (t - last[1]) <= HOLD_SEC:
            return last[0], 1
        self._ema.pop(key, None)
        self._last.pop(key, None)
        return np.zeros((21, 3), np.float32), 0

    def push(self, r, t, lh_fix=None, rh_fix=None):
        """r: TasksResult (넘파이 배열). lh_fix/rh_fix: HandRescue 복구 좌표."""
        self.t.append(t)
        lh = r.lh if r.lh is not None else lh_fix
        rh = r.rh if r.rh is not None else rh_fix
        lh_val, lh_det = self._hand_with_hold("lh", lh, t)
        rh_val, rh_det = self._hand_with_hold("rh", rh, t)
        self.lh.append(lh_val)
        self.rh.append(rh_val)
        self.pose.append(r.pose if r.pose is not None
                         else np.zeros((33, 3), np.float32))
        self.face.append(r.face if r.face is not None
                         else np.zeros((478, 2), np.float32))
        self.det["lh"].append(lh_det)
        self.det["rh"].append(rh_det)
        self.det["pose"].append(1 if r.pose is not None else 0)
        self.det["face"].append(1 if r.face is not None else 0)

    def prune_before(self, t_min):
        while self.t and self.t[0] < t_min:
            self.t.pop(0); self.lh.pop(0); self.rh.pop(0)
            self.pose.pop(0); self.face.pop(0)
            for q in self.det.values():
                q.pop(0)

    def clear(self):
        self.__init__(self.alpha)

    def __len__(self):
        return len(self.t)

    def duration(self):
        return (self.t[-1] - self.t[0]) if len(self.t) >= 2 else 0.0

    def hand_seen_recently(self, now, sec=0.5):
        """최근 sec초 내 손 검출 여부 (없으면 추론 생략 = idle)."""
        for i in range(len(self.t) - 1, -1, -1):
            if now - self.t[i] > sec:
                break
            if self.det["lh"][i] or self.det["rh"][i]:
                return True
        return False

    def hand_moving_recently(self, now, sec=0.5, th=0.06):
        """최근 sec초 내 손 '움직임' 여부.
        [변경 이유] 기존 이미지좌표 절대 std(0.005)는 카메라가 멀면(어깨폭이
        화면에서 작으면) 짧고 작은 동작이 문턱을 못 넘어 추론이 아예 안 열림
        (웹캠 실사용 보고). -> 어깨너비 정규화 변위(range) 기반으로 교체:
        거리 불변 + 순간 동작(1~2프레임 스파이크)에 민감."""
        lh_seq, rh_seq, sw = [], [], []
        for i in range(len(self.t) - 1, -1, -1):
            if now - self.t[i] > sec:
                break
            if self.det["lh"][i]:
                lh_seq.append(self.lh[i][:, :2])
            if self.det["rh"][i]:
                rh_seq.append(self.rh[i][:, :2])
            if self.det["pose"][i]:
                sw.append(abs(self.pose[i][11, 0] - self.pose[i][12, 0]))
        shoulder = float(np.median(sw)) if sw else 0.2
        disp = 0.0
        for seq in (lh_seq, rh_seq):
            if len(seq) >= 2:   # 저fps 웹캠에서 짧은 동작도 2프레임이면 판정
                arr = np.stack(seq)
                disp = max(disp, float((arr.max(0) - arr.min(0)).max()))
        return disp / max(shoulder, 1e-3) > th

    def to_features(self, handedness):
        """축적분 -> 30fps 시간축 리샘플 -> (T,FEAT). 학습과 동일 코드 경로."""
        ts = np.asarray(self.t, np.float64)
        n_out = max(int(round(self.duration() * TARGET_FPS)) + 1, 2)
        grid = np.linspace(ts[0], ts[-1], n_out)
        lh = _interp_time(np.stack(self.lh), ts, grid)
        rh = _interp_time(np.stack(self.rh), ts, grid)
        pose = _interp_time(np.stack(self.pose), ts, grid)
        face = _interp_time(np.stack(self.face), ts, grid)
        det = {k: (_interp_time(np.asarray(v, np.float32)[:, None], ts, grid)[:, 0]
                   > 0.5).astype(np.int8)
               for k, v in self.det.items()}
        body, face_xy, conf, _ = build_features(lh, rh, pose, face, det, handedness)
        return build_frame_features(body, face_xy, conf)


def hands_active(r):
    """--record 구간 캡처 전용 (연속 인식에서는 사용 안 함)."""
    if r.pose is None:
        return False
    cy = (r.pose[11, 1] + r.pose[12, 1]) / 2
    w = abs(r.pose[11, 0] - r.pose[12, 0]) + 1e-6
    for hand in (r.lh, r.rh):
        if hand is not None and (hand[0, 1] - cy) / w < ACTIVE_Y:
            return True
    return False


# ---------------------------------------------------------------------------
# 녹화 모드: 내 수어를 학습 데이터 형식으로 저장 (개인화)
# ---------------------------------------------------------------------------
MANIFEST_KEYS = ["file", "gloss_id", "express", "direction_source",
                 "direction_target", "n_frames", "start_frame", "end_frame",
                 "gloss_start", "gloss_end",
                 "video_id", "view", "handedness", "korean_text", "thema"]


def save_recording(data_root, gloss, feat, handedness):
    clip_dir = os.path.join(data_root, "clips")
    os.makedirs(clip_dir, exist_ok=True)
    stamp = time.strftime("%m%d%H%M%S")
    name = f"USER_{stamp}_U.npz"
    n = len(feat)
    np.savez_compressed(os.path.join(clip_dir, name),
                        feat=feat,
                        nms=np.zeros((n, 8), np.int8),
                        conf=np.ones((n, BODY_N), np.float32))
    row = {"file": f"clips/{name}", "gloss_id": gloss, "express": "s",
           "direction_source": "", "direction_target": "",
           "n_frames": n, "start_frame": 0, "end_frame": n - 1,
           "gloss_start": 0, "gloss_end": n - 1,
           "video_id": f"USER_{stamp}", "view": "U",
           "handedness": handedness, "korean_text": "", "thema": "user"}
    mpath = os.path.join(data_root, "manifest.csv")
    with open(mpath, "a", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=MANIFEST_KEYS).writerow(row)
    return name


# ---------------------------------------------------------------------------
def predict_window(model, mean, std, id2g, feat, zero_cols=None):
    """(n,FEAT) -> 마지막 T_FIXED 프레임 윈도우로 top-3 예측.
    학습과 동일: 초과분은 버리지 않고 최근 T_FIXED만 사용(꼬리 정렬),
    부족하면 앞쪽 edge-pad. zero_cols: ablation 학습 모델과 입력 일치용."""
    n = feat.shape[0]
    if n >= T_FIXED:
        win = feat[-T_FIXED:]
    else:
        pad = np.repeat(feat[:1], T_FIXED - n, axis=0)
        win = np.concatenate([pad, feat], axis=0)
    win = (win - mean) / (std + 1e-6)
    if zero_cols is not None:
        win[:, zero_cols] = 0.0
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(win)[None]), -1)[0].numpy()
    order = prob.argsort()[::-1]
    return [(id2g[int(i)], float(prob[i])) for i in order[:3]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sign_model.pt")
    ap.add_argument("--source", default="0")
    ap.add_argument("--record", default=None, metavar="GLOSS",
                    help="인식 대신 해당 gloss 학습 클립으로 저장")
    ap.add_argument("--data", default="preprocessed_gloss",
                    help="--record 저장 위치")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--hq", action="store_true",
                    help="고품질 MediaPipe pose (느림)")
    ap.add_argument("--smooth", type=float, default=0.6,
                    help="랜드마크 EMA 계수 (1.0=스무딩 끄기)")
    ap.add_argument("--proc-width", type=int, default=640,
                    help="MediaPipe 처리 해상도")
    ap.add_argument("--no-rescue", action="store_true",
                    help="손 크롭 재검출(손등 대응) 끄기")
    ap.add_argument("--conf", type=float, default=CONF_TH,
                    help="confidence 문턱")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    handedness = "left_handed" if args.left_handed else "right_handed"
    model, _, id2g, mean, std, zero_cols = load_checkpoint(args.model)
    print(f"모델 로드: {len(id2g)}개 gloss, T_FIXED={T_FIXED}")
    if args.record:
        print(f"[녹화 모드] '{args.record}' 클립 수집 -> {args.data}/")

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"입력을 열 수 없음: {args.source}")
    is_cam = isinstance(src, int)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    buf = LandmarkBuffer(smooth_alpha=args.smooth)
    rescue = None if args.no_rescue else HandRescue()

    # 연속 인식 상태 — 런(run) 기반 피크 방출:
    # [변경 이유] 짧은 글로스(나이:3살 0.26s 등)는 top-1 유지가 1틱뿐이라
    # '연속 K틱' 스무딩이 놓침(실측). top-1이 바뀌는 순간 직전 런의 최대
    # 확률로 방출 판정. 1틱 런은 문턱 +0.05 가산(노이즈 억제),
    # 같은 단어는 REFRACTORY초 내 재방출 금지(overlap 중복 제거).
    last_pred = []
    word_seq = []                 # 누적 글로스 시퀀스 (LLM 번역 입력용)
    run_g, run_max, run_len = None, 0.0, 0
    last_emit = {}                # gloss -> 마지막 방출 시각
    REFRACTORY = 2.0
    last_infer_t = 0.0
    last_motion_t = -1e9
    idle_since = None

    def finish_run(t_now):
        """현재 top-1 런 종료 -> 방출 판정."""
        nonlocal run_g, run_max, run_len
        if run_g is not None:
            th = args.conf + (0.05 if run_len == 1 else 0.0)
            if (run_max >= th
                    and t_now - last_emit.get(run_g, -1e9) > REFRACTORY):
                word_seq.append(run_g)       # LLM 번역용 누적
                last_emit[run_g] = t_now
                print(f"[{t_now:7.2f}s] {run_g}  ({run_max:.2f})"
                      f"  누적: {word_seq}")
        run_g, run_max, run_len = None, 0.0, 0

    # --record 구간 캡처 상태
    recording = False
    rest_since = None
    n_saved = 0
    rec_buf = LandmarkBuffer(smooth_alpha=args.smooth)

    frame_i = 0
    fps_hist = collections.deque(maxlen=30)
    prev_wall = time.time()

    # [변경 이유] Holistic -> Tasks API. VIDEO 모드 트래킹 + 완화된
    # tracking confidence로 손등/겹침/빠른 동작에서 검출 유지.
    # GPU delegate는 지원 환경이면 자동 사용, 아니면 CPU 폴백 (내부 처리).
    # face_stride=2: 얼굴 검출을 격프레임으로 -> fps 상승 -> 짧은 동작의
    # 실제 캡처 프레임 수 증가 (나이:3살 등 0.2초대 수어 인식률 개선)
    lmk = TasksLandmarker(proc_width=args.proc_width, use_gpu=True,
                          pose_model="pose_full" if args.hq else "pose",
                          face_stride=2)
    try:
        t_start = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            now = (frame_i / src_fps) if not is_cam else time.time()
            wall = time.time()
            fps_hist.append(1.0 / max(wall - prev_wall, 1e-6))
            prev_wall = wall

            # Tasks VIDEO 모드: 단조 증가 ms 타임스탬프 필요
            t_ms = (frame_i * 1000.0 / src_fps) if not is_cam \
                else (wall - t_start) * 1000.0
            r = lmk.process(frame, t_ms)

            # 손등/겹침 대응: 실패한 손을 원본 해상도 크롭으로 재검출
            lh_fix = rh_fix = None
            if rescue is not None and r.pose is not None:
                if r.lh is None:
                    lh_fix = rescue.recover(frame, r.pose, r.pose_vis, "lh")
                if r.rh is None:
                    rh_fix = rescue.recover(frame, r.pose, r.pose_vis, "rh")

            if args.record:
                # ---- 구간 캡처 (학습 데이터 수집 전용) ----
                active = hands_active(r)
                if active:
                    if not recording:
                        recording = True
                        rec_buf.clear()
                        print(">> 수어 감지, 녹화 중...")
                    rec_buf.push(r, now, lh_fix, rh_fix)
                    rest_since = None
                elif recording:
                    if rest_since is None:
                        rest_since = now
                    elif now - rest_since >= REST_SEC:
                        recording = False
                        if rec_buf.duration() >= MIN_SEG_SEC:
                            feat = rec_buf.to_features(handedness)
                            name = save_recording(args.data, args.record,
                                                  feat, handedness)
                            n_saved += 1
                            print(f"<< 저장 {n_saved}개째: {name}")
                        rec_buf.clear()
            else:
                # ---- 연속 슬라이딩 윈도우 인식 ----
                buf.push(r, now, lh_fix, rh_fix)
                buf.prune_before(now - WIN_SEC - 0.5)

                # [변경 이유] 게이트가 추론까지 막으면 화면 확률이 동결되어
                # 사용자가 상태를 알 수 없음(웹캠 실사용 보고).
                # -> 추론/표시는 손만 보이면 항상, 게이트는 '단어 방출'만 제어.
                #    움직임 감지 후 MOTION_HOLD 동안 유지 -> 짧은 동작이 끝난
                #    직후의 윈도우들(동작 전체 포함)도 방출 평가를 받음.
                hand_now = buf.hand_seen_recently(now, 0.5)
                if hand_now and buf.hand_moving_recently(now, 0.5):
                    last_motion_t = now
                motion_active = (now - last_motion_t) < MOTION_HOLD

                if not motion_active:
                    if idle_since is None:
                        idle_since = now
                    elif now - idle_since >= IDLE_RESET_SEC:
                        # idle: 문장 경계 -> 마지막 런 방출 + 상태 리셋
                        finish_run(now)
                        last_emit.clear()   # 다음 문장에서 같은 단어 재사용 가능
                else:
                    idle_since = None

                if (hand_now and buf.duration() >= MIN_WIN_SEC
                        and now - last_infer_t >= INFER_EVERY):
                    last_infer_t = now
                    top3 = predict_window(model, mean, std, id2g,
                                          buf.to_features(handedness),
                                          zero_cols)
                    last_pred = top3          # 화면 표시는 항상 갱신
                    # [변경 이유] 손모양 판별 강화 후 휴식 자세의 이완된 손이
                    # 특정 글로스로 읽히는 오탐 발생 -> 방출은 손이 수어
                    # 공간(가슴 위)에 있을 때만 (손 올리기/내리기 구간 차단)
                    if motion_active and hands_active(r):
                        g, p = top3[0]
                        # [변경 이유] blank 클래스: 전이/대기 윈도우를 모델이
                        # 직접 판정 -> blank이면 진행 런만 마감하고 방출 없음
                        # (게이트 휴리스틱의 모델 수준 대체)
                        if g == BLANK:
                            finish_run(now)
                        elif g == run_g:
                            run_len += 1
                            run_max = max(run_max, p)
                        else:
                            finish_run(now)   # 직전 런 방출 판정
                            run_g, run_max, run_len = g, p, 1
                    else:
                        finish_run(now)       # 모션/자세 이탈 -> 진행 런 마감

            if not args.no_display:
                annotated = draw_landmarks(frame.copy(), r)
                disp = cv2.flip(annotated, 1) if is_cam else annotated
                cur_fps = np.mean(fps_hist) if fps_hist else 0
                mov_tag = ("MOV" if (now - last_motion_t) < MOTION_HOLD
                           else "IDLE")
                lines = [(f"{cur_fps:.0f}fps  win={T_FIXED}f  [{mov_tag}]",
                          (15, 10), False,
                          (0, 255, 0) if mov_tag == "MOV" else (150, 150, 150))]
                if args.record:
                    lines.append((f"녹화 모드: {args.record} (저장 {n_saved}개)",
                                  (15, 40), False, (80, 180, 255)))
                elif last_pred:
                    g, p = last_pred[0]
                    lines.append((f"{g}  {p*100:.0f}%", (15, 45), True,
                                  (255, 255, 0)))
                    sub = "   ".join(f"{gg}({pp:.2f})" for gg, pp in last_pred[1:])
                    lines.append((sub, (15, 100), False, (200, 200, 200)))
                if word_seq:
                    lines.append(("단어열: " + " ".join(word_seq[-8:]),
                                  (15, 135), False, (255, 180, 80)))
                disp = draw_korean(disp, lines)
                cv2.imshow("KSL Continuous (q: 종료)", disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        # 스트림 종료: 진행 중이던 마지막 런 방출 (파일 끝 단어 누락 방지)
        if not args.record and frame_i:
            finish_run(now)
    finally:
        lmk.close()
    cap.release()
    cv2.destroyAllWindows()
    if not args.record:
        print("\n최종 글로스 시퀀스 (LLM 번역 입력):", word_seq)
    else:
        print(f"\n총 {n_saved}개 저장. 재학습: "
              f".venv310/Scripts/python.exe train_transformer.py")
    print(f"처리 {frame_i}프레임, 평균 {frame_i/(time.time()-t_start):.1f} FPS")


if __name__ == "__main__":
    main()
