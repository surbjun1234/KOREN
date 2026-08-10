"""
2025 한국어-한국수어 병렬 말뭉치(국립국어원) 전처리 파이프라인.

예시 폴더 실제 스키마 기준으로 작성됨.
- 입력: {ID}.mp4 (정면, 학습 주 입력) + {ID}_L.mp4 / {ID}_R.mp4 (좌/우 45°, 증강용)
        {ID}.json (랜드마크 없음! 어노테이션만)
- JSON 구조:
    krlgg_sntenc.koreanText              : 한국어 원문
    sign_script.sign_gestures_strong[]   : 우세손 gloss 구간 (start,end,gloss_id,express,direction)
    sign_script.sign_gestures_weak[]     : 비우세손 gloss 구간
    sign_script.sentence_loc[]           : gloss 구간 ↔ 한국어 어절(loc,word) 정렬
    nms_script                           : 8종 비수지 (Mmo,Hno,Mo1,Hs,EBf,Mctr,Ci,Ebu) 구간
    potogrf                              : fps, width, height, sl_speaker_hand 등 메타

핵심 처리
1. MediaPipe Holistic으로 프레임별 랜드마크 직접 추출 (JSON엔 없으므로)
2. 우세손 정규화: sl_speaker_hand로 [우세손, 비우세손] 채널 고정
   (오른손잡이면 strong=MediaPipe right_hand 로 실측 확인됨)
3. 어깨중심 이동 + 어깨너비 스케일 정규화 (체형/거리 불변)
4. 초 단위 어노테이션 -> 실제 fps(29.97) 기준 프레임 인덱스
5. gloss 구간(우세/비우세 분리 유지), 비수지 (T,8) 멀티핫, sentence_loc 정렬을 함께 저장
6. 슬라이딩윈도우(고립단어) 학습과 CTC(연속) 학습 양쪽에 바로 쓰도록 npz + sidecar json 산출
"""

import json
import os
import glob
import numpy as np
import cv2
import mediapipe as mp


# ---------------------------------------------------------------------------
# 상수 정의 (실제 스키마 확정값)
# ---------------------------------------------------------------------------
NMS_CATEGORIES = ["Mmo", "Hno", "Mo1", "Hs", "EBf", "Mctr", "Ci", "Ebu"]  # ← 정확한 8종

# Pose 33개 중: 코(정규화·거리·얼굴크롭 기준점) + 어깨/팔꿈치/손목.
# [참고] 팔당 6점(pose측 손 앵커 17~22 추가, 총 13점) 구성을 실측 비교했으나
# 첫 글로스 인식이 체계적으로 퇴행(16/16 -> 13/16)하여 7점으로 롤백함.
# 손 상승(리드인) 정보가 강화되면서 blank 클래스와 첫 글로스 prefix 윈도우의
# 혼동이 커진 것이 원인. 데이터가 커지면 재시도 가치는 있음.
POSE_SUBSET = [0, 11, 12, 13, 14, 15, 16]
POSE_NAMES = ["nose", "l_shoulder", "r_shoulder",
              "l_elbow", "r_elbow", "l_wrist", "r_wrist"]
L_SHOULDER_FULL, R_SHOULDER_FULL = 11, 12  # 정규화 기준(원본 pose 인덱스)

# Face 468/478개 중 비수지 표현 부위 (x,y만 사용)
FACE_BROW_L = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]        # 왼 눈썹 10
FACE_BROW_R = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]  # 오른 눈썹 10
FACE_LIPS = [  # 입술 40 (바깥 20 + 안쪽 20) — 마우딩(Mmo)/Mo1/Mctr 판별
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
]
# 눈: 눈꼬리 2 + 윗꺼풀 2 + 아랫꺼풀 2 (각 6점) — 뜨기/감기/크게뜨기 포착
# (풀 윤곽 16점씩은 소데이터에서 성능 저하 확인되어 압축)
FACE_EYE_L = [33, 133, 159, 158, 145, 153]
FACE_EYE_R = [362, 263, 386, 385, 374, 380]
FACE_JAW = [152, 176, 400, 136, 365]   # 턱 윤곽 5 — 고개 끄덕임/젓기 추적
FACE_NOSE = [1, 2]                     # 코 중앙, 코 아래 끝
FACE_IRIS = [468, 473]                 # 홍채 중심 2 (refine=True 필수) — 시선 추적
FACE_CHEEK = [50, 280, 205, 425, 187, 411]  # 볼 6 — 볼 부풀리기(Ci) 감지
FACE_SUBSET = (FACE_BROW_L + FACE_BROW_R + FACE_EYE_L + FACE_EYE_R
               + FACE_LIPS + FACE_JAW + FACE_NOSE + FACE_IRIS + FACE_CHEEK)

HAND_N = 21
POSE_N = len(POSE_SUBSET)   # 7
FACE_N = len(FACE_SUBSET)   # 67
BODY_N = HAND_N * 2 + POSE_N  # 49 (우세손21 + 비우세손21 + pose7)


# ===========================================================================
# MediaPipe Tasks API 랜드마커
# [변경 이유] Holistic(legacy) -> Tasks API(HandLandmarker/PoseLandmarker/
# FaceLandmarker) 마이그레이션. Tasks의 개선된 손 모델 + VIDEO 모드 트래킹으로
# 손등/겹침/빠른 동작 검출 안정성 향상. 반환 형식은 기존 extract_landmarks와
# 완전 동일하게 유지해 build_features 이하 파이프라인 무수정.
# ===========================================================================
from mediapipe.tasks import python as mp_tasks          # noqa: E402
from mediapipe.tasks.python import vision as mp_vision  # noqa: E402
import urllib.request                                    # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
TASK_MODELS = {
    "hand": ("hand_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task"),
    "pose": ("pose_landmarker_lite.task",
             "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"),
    "pose_full": ("pose_landmarker_full.task",
                  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_full/float16/1/pose_landmarker_full.task"),
    "face": ("face_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task"),
}


def _model_path(key):
    """모델 파일 확보 (없으면 자동 다운로드)."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    name, url = TASK_MODELS[key]
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        print(f"  {name} 다운로드 중...")
        urllib.request.urlretrieve(url, path)
    return path


def _read_model_bytes(key):
    with open(_model_path(key), "rb") as f:
        return f.read()


def _base_options(key, use_gpu):
    """GPU delegate 시도 -> 미지원(Windows 등)이면 CPU 자동 폴백.

    [변경 이유] model_asset_path를 쓰면 MediaPipe의 내부 C++ 파일 로더가
    경로에 비ASCII(한글 등) 문자가 섞였을 때 파일을 못 여는 버그가 있음
    (실측: "손말잇기" 같은 한글 폴더명에서 RuntimeError). 파이썬에서
    바이트를 직접 읽어 model_asset_buffer로 넘기면 경로 문자셋과 무관하게
    항상 동작한다.
    """
    data = _read_model_bytes(key)
    if use_gpu:
        return mp_tasks.BaseOptions(model_asset_buffer=data,
                                    delegate=mp_tasks.BaseOptions.Delegate.GPU)
    return mp_tasks.BaseOptions(model_asset_buffer=data)


class TasksResult:
    """프레임 1개 처리 결과 (전부 넘파이, 전체 프레임 정규화 좌표)."""
    __slots__ = ("lh", "rh", "pose", "face", "pose_vis")

    def __init__(self):
        self.lh = self.rh = self.pose = self.face = self.pose_vis = None


class TasksLandmarker:
    """Hand/Pose/Face Landmarker 통합 래퍼.

    - VIDEO 모드 + min_tracking_confidence 완화: 이전 프레임 트래킹을 적극
      활용해 손등/겹침에서 검출이 불필요하게 끊기지 않게 함.
    - 좌/우 손 배정: handedness 라벨 대신 pose 손목 근접도로 결정
      (겹침 시 라벨 스왑 오류 방지, 미검출 pose 시 라벨 폴백).
    - 얼굴: FaceLandmarker 내장 검출기(short-range)는 상반신 전체 프레임에서
      얼굴이 작아 실패함(실측 0%) -> Holistic 내부 방식처럼 pose 코 주변을
      원본 해상도로 크롭해 검출 (실측 478점 성공, 홍채 포함).
    """

    def __init__(self, proc_width=960, use_gpu=True, pose_model="pose",
                 face_stride=1):
        # face_stride: N프레임마다 1회만 얼굴 검출 (사이엔 직전 결과 재사용).
        # 얼굴은 손보다 느리게 변하므로 실시간(=2)에서 fps를 크게 아껴
        # 짧은 수어 동작의 실프레임 확보에 기여. 오프라인은 1(매 프레임).
        self.face_stride = max(int(face_stride), 1)
        self._face_cache = None
        self._frame_no = 0
        def make(factory, options_cls, key, **kw):
            for gpu in ([True, False] if use_gpu else [False]):
                try:
                    return factory(options_cls(
                        base_options=_base_options(key, gpu), **kw))
                except Exception:
                    if not gpu:
                        raise
            return None

        self.hand = make(mp_vision.HandLandmarker.create_from_options,
                         mp_vision.HandLandmarkerOptions, "hand",
                         running_mode=mp_vision.RunningMode.VIDEO, num_hands=2,
                         min_hand_detection_confidence=0.4,
                         min_hand_presence_confidence=0.4,
                         min_tracking_confidence=0.3)
        self.pose = make(mp_vision.PoseLandmarker.create_from_options,
                         mp_vision.PoseLandmarkerOptions, pose_model,
                         running_mode=mp_vision.RunningMode.VIDEO, num_poses=1,
                         min_pose_detection_confidence=0.5,
                         min_tracking_confidence=0.5)
        # 얼굴은 크롭(위치·크기 가변) 입력이라 IMAGE 모드 사용
        self.face = make(mp_vision.FaceLandmarker.create_from_options,
                         mp_vision.FaceLandmarkerOptions, "face",
                         running_mode=mp_vision.RunningMode.IMAGE, num_faces=1,
                         min_face_detection_confidence=0.4)
        self.proc_width = proc_width
        self._ts = 0

    def close(self):
        for m in (self.hand, self.pose, self.face):
            m.close()

    def _next_ts(self, t_ms):
        self._ts = max(int(t_ms), self._ts + 1)   # VIDEO 모드 단조 증가 보장
        return self._ts

    @staticmethod
    def _to_arr(lms, dims=3):
        if dims == 3:
            return np.array([(p.x, p.y, p.z) for p in lms], np.float32)
        return np.array([(p.x, p.y) for p in lms], np.float32)

    def _assign_hands(self, hres, pose_arr):
        """좌/우 손 배정: pose 손목 근접도 우선, 폴백은 handedness 라벨."""
        hands = [self._to_arr(h) for h in hres.hand_landmarks]
        labels = [c[0].category_name for c in hres.handedness]
        lh = rh = None
        if not hands:
            return lh, rh
        if pose_arr is not None:
            lw, rw = pose_arr[15, :2], pose_arr[16, :2]
            if len(hands) == 1:
                d_l = np.linalg.norm(hands[0][0, :2] - lw)
                d_r = np.linalg.norm(hands[0][0, :2] - rw)
                if d_l < d_r:
                    lh = hands[0]
                else:
                    rh = hands[0]
            else:
                d00 = (np.linalg.norm(hands[0][0, :2] - lw)
                       + np.linalg.norm(hands[1][0, :2] - rw))
                d01 = (np.linalg.norm(hands[0][0, :2] - rw)
                       + np.linalg.norm(hands[1][0, :2] - lw))
                lh, rh = (hands[0], hands[1]) if d00 <= d01 else (hands[1], hands[0])
        else:
            for h, lab in zip(hands, labels):
                if lab == "Left" and lh is None:
                    lh = h
                elif rh is None:
                    rh = h
        return lh, rh

    def _detect_face(self, frame_bgr, pose_arr):
        """pose 코 주변 원본 해상도 크롭 -> FaceLandmarker (478점, 홍채 포함)."""
        H, W = frame_bgr.shape[:2]
        if pose_arr is not None:
            nose = pose_arr[0]
            sh_w = abs(pose_arr[11, 0] - pose_arr[12, 0]) * W
            side = int(np.clip(sh_w * 2.4, 160, min(H, W)))
            cx, cy = int(nose[0] * W), int(nose[1] * H)
            x0 = int(np.clip(cx - side // 2, 0, max(W - side, 0)))
            y0 = int(np.clip(cy - side * 0.55, 0, max(H - side, 0)))
            x1, y1 = min(x0 + side, W), min(y0 + side, H)
            crop = frame_bgr[y0:y1, x0:x1]
        else:
            crop, x0, y0 = frame_bgr, 0, 0
            x1, y1 = W, H
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        r = self.face.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not r.face_landmarks:
            return None
        arr = self._to_arr(r.face_landmarks[0], dims=2)
        cw, ch = x1 - x0, y1 - y0
        arr[:, 0] = (arr[:, 0] * cw + x0) / W    # 크롭 -> 전체 프레임 좌표 복원
        arr[:, 1] = (arr[:, 1] * ch + y0) / H
        return arr

    def process(self, frame_bgr, t_ms):
        """BGR 프레임 1개 -> TasksResult.
        pose/hands는 축소 프레임(속도), 얼굴은 원본 크롭(정밀도)."""
        res = TasksResult()
        ts = self._next_ts(t_ms)

        proc = frame_bgr
        if frame_bgr.shape[1] > self.proc_width:
            s = self.proc_width / frame_bgr.shape[1]
            proc = cv2.resize(frame_bgr, None, fx=s, fy=s)
        rgb = np.ascontiguousarray(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        pr = self.pose.detect_for_video(img, ts)
        if pr.pose_landmarks:
            res.pose = self._to_arr(pr.pose_landmarks[0])
            res.pose_vis = np.array(
                [p.visibility for p in pr.pose_landmarks[0]], np.float32)

        hr = self.hand.detect_for_video(img, ts)
        res.lh, res.rh = self._assign_hands(hr, res.pose)

        # 얼굴: face_stride 간격으로만 검출, 사이 프레임은 캐시 재사용
        self._frame_no += 1
        if (self._frame_no - 1) % self.face_stride == 0:
            self._face_cache = self._detect_face(frame_bgr, res.pose)
        res.face = self._face_cache
        return res


# ---------------------------------------------------------------------------
# 1. 영상 -> 프레임별 원시 랜드마크
# ---------------------------------------------------------------------------
def fill_gaps(arr, det, max_gap=10):
    """손 겹침 등으로 생긴 짧은 미검출 구간(<=max_gap 프레임)을
    앞뒤 검출 프레임으로 선형 보간하고 det=1로 채운다."""
    det = det.copy()
    T = len(det)
    i = 0
    while i < T:
        if det[i] == 0:
            j = i
            while j < T and det[j] == 0:
                j += 1
            if 0 < i and j < T and (j - i) <= max_gap:
                a, b = arr[i - 1], arr[j]
                for k in range(i, j):
                    w = (k - i + 1) / (j - i + 1)
                    arr[k] = (1 - w) * a + w * b
                det[i:j] = 1
            i = j
        else:
            i += 1
    return arr, det


def extract_landmarks(video_path):
    """영상 전체를 MediaPipe Tasks API로 처리.
    [변경 이유] Holistic -> Tasks 마이그레이션. 반환 형식은 기존과 완전 동일:
      lh, rh : (T,21,3)  왼/오른손 (xyz 정규화좌표)
      pose   : (T,33,3)  전체 pose (정규화 위해 어깨 원본 필요)
      face   : (T,478,2) 얼굴 (xy만, 홍채 포함)
      det    : dict of (T,) 검출여부 마스크
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    ok, fr = cap.read()
    while ok:
        frames.append(fr)
        ok, fr = cap.read()
    cap.release()
    T = len(frames)

    lh = np.zeros((T, HAND_N, 3), np.float32)
    rh = np.zeros((T, HAND_N, 3), np.float32)
    pose = np.zeros((T, 33, 3), np.float32)
    face = np.zeros((T, 478, 2), np.float32)
    det = {"lh": np.zeros(T, np.int8), "rh": np.zeros(T, np.int8),
           "pose": np.zeros(T, np.int8), "face": np.zeros(T, np.int8)}

    lmk = TasksLandmarker(proc_width=960)   # 오프라인: 정밀도 여유
    for i, fr in enumerate(frames):
        r = lmk.process(fr, int(i * 1000.0 / max(fps, 1)))
        if r.lh is not None:
            lh[i] = r.lh
            det["lh"][i] = 1
        if r.rh is not None:
            rh[i] = r.rh
            det["rh"][i] = 1
        if r.pose is not None:
            pose[i] = r.pose
            det["pose"][i] = 1
        if r.face is not None:
            face[i] = r.face
            det["face"][i] = 1
    lmk.close()

    # 손 겹침으로 인한 짧은 미검출 구간 보간 (좌/우 손)
    lh, det["lh"] = fill_gaps(lh, det["lh"])
    rh, det["rh"] = fill_gaps(rh, det["rh"])
    return lh, rh, pose, face, det, fps, T


# ---------------------------------------------------------------------------
# 2. 우세손 정규화 + 좌표 정규화
# ---------------------------------------------------------------------------
def build_features(lh, rh, pose, face, det, handedness):
    """우세손 기준 채널 구성 + 어깨중심/어깨너비 정규화.
    좌표계: 매 프레임 양어깨 중점을 원점, 어깨너비를 1로 하는 상대좌표
    (x,y는 어깨너비로 나눔, z는 스케일만 적용) -> 카메라 거리/체형 불변.
    반환:
      body : (T, BODY_N, 3)  [우세손21, 비우세손21, pose POSE_N]
      face_xy : (T, FACE_N, 2)
      conf : (T, BODY_N)     점별 검출 신뢰(0/1)
      face_conf : (T,)
    """
    T = lh.shape[0]

    # (a) 우세손 = strong. 오른손잡이 -> right_hand (실측 확인). 왼손잡이 -> left_hand.
    if handedness == "left_handed":
        dom, non = lh, rh
        dom_det, non_det = det["lh"], det["rh"]
    else:  # right_handed (기본)
        dom, non = rh, lh
        dom_det, non_det = det["rh"], det["lh"]

    pose_sub = pose[:, POSE_SUBSET, :]          # (T,11,3)
    body = np.concatenate([dom, non, pose_sub], axis=1)  # (T,53,3)
    face_xy = face[:, FACE_SUBSET, :]           # (T,34,2)

    conf = np.concatenate([
        np.repeat(dom_det[:, None], HAND_N, axis=1),
        np.repeat(non_det[:, None], HAND_N, axis=1),
        np.repeat(det["pose"][:, None], POSE_N, axis=1),
    ], axis=1).astype(np.float32)                # (T,53)
    face_conf = det["face"].astype(np.float32)   # (T,)

    # (b) 어깨중심 이동 + 어깨너비 스케일 (프레임별)
    l_sh = pose[:, L_SHOULDER_FULL, :2]          # (T,2)
    r_sh = pose[:, R_SHOULDER_FULL, :2]
    center = (l_sh + r_sh) / 2.0                  # (T,2)
    width = np.linalg.norm(l_sh - r_sh, axis=1) + 1e-6  # (T,)

    def norm_xy(arr):  # arr (T,N,C>=2)
        out = arr.copy()
        out[..., 0] = (arr[..., 0] - center[:, None, 0]) / width[:, None]
        out[..., 1] = (arr[..., 1] - center[:, None, 1]) / width[:, None]
        if arr.shape[-1] == 3:                    # z는 스케일만
            out[..., 2] = arr[..., 2] / width[:, None]
        return out

    body = norm_xy(body)
    face_xy = norm_xy(face_xy)

    # (c) 미검출 프레임(어깨 없음) 및 미검출 점 마스킹 -> 0
    pose_missing = det["pose"] == 0
    body[pose_missing] = 0.0
    face_xy[pose_missing] = 0.0
    body[conf == 0] = 0.0
    face_xy[face_conf == 0] = 0.0
    return body, face_xy, conf, face_conf


# ---------------------------------------------------------------------------
# 3. 어노테이션 -> 프레임 라벨
# ---------------------------------------------------------------------------
def t2f(t, fps, T):
    return int(min(max(round(t * fps), 0), T - 1))


def segments(gestures, fps, T):
    """gloss 구간 리스트 -> [(start_f,end_f,gloss_id,express,source,target)]"""
    out = []
    for g in gestures:
        out.append((
            t2f(g["start"], fps, T), t2f(g["end"], fps, T),
            g["gloss_id"], g.get("express", "s"),
            g["direction"].get("source", ""), g["direction"].get("target", ""),
        ))
    return out


def nms_multihot(nms_script, fps, T):
    mat = np.zeros((T, len(NMS_CATEGORIES)), np.int8)
    for col, key in enumerate(NMS_CATEGORIES):
        segs = nms_script.get(key)
        if not segs:
            continue
        for s in segs:
            a, b = t2f(s["start"], fps, T), t2f(s["end"], fps, T)
            mat[a:b + 1, col] = 1
    return mat


# ---------------------------------------------------------------------------
# 4. 샘플 하나 전처리
# ---------------------------------------------------------------------------
def preprocess_sample(json_path, video_path, out_dir):
    with open(json_path, encoding="utf-8") as f:
        d = json.load(f)

    sid = d["id"]
    handedness = d["potogrf"]["sl_speaker_hand"]

    lh, rh, pose, face, det, fps, T = extract_landmarks(video_path)
    body, face_xy, conf, face_conf = build_features(lh, rh, pose, face, det, handedness)

    strong = segments(d["sign_script"]["sign_gestures_strong"], fps, T)
    weak = segments(d["sign_script"]["sign_gestures_weak"], fps, T)
    nms = nms_multihot(d["nms_script"], fps, T)

    # gloss 시퀀스(우세손, 시작시간순) — CTC/번역 타깃
    gloss_seq = [g[2] for g in sorted(strong, key=lambda x: x[0])]

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, f"{sid}.npz"),
        body=body, face=face_xy, conf=conf, face_conf=face_conf, nms=nms,
    )
    sidecar = {
        "id": sid,
        "korean_text": d["krlgg_sntenc"]["koreanText"],
        "realm": d["krlgg_sntenc"]["realm"], "thema": d["krlgg_sntenc"]["thema"],
        "handedness": handedness,
        "fps": fps, "n_frames": T,
        "gloss_strong": strong, "gloss_weak": weak,
        "gloss_seq": gloss_seq,
        "sentence_loc": d["sign_script"]["sentence_loc"],
        "nms_categories": NMS_CATEGORIES,
        "body_layout": {"dominant_hand": [0, 21], "nondominant_hand": [21, 42], "pose": [42, 53]},
        "detection_rate": {k: float(v.mean()) for k, v in det.items()},
    }
    with open(os.path.join(out_dir, f"{sid}.meta.json"), "w", encoding="utf-8") as f:
        json.dump(sidecar, f, ensure_ascii=False, indent=2)

    return sid, body.shape, T, gloss_seq, sidecar["detection_rate"]


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    SRC = "예시"
    OUT = "preprocessed"
    manifest = []
    for jp in sorted(glob.glob(os.path.join(SRC, "*.json"))):
        vid = jp[:-5] + ".mp4"   # 정면 영상
        sid, shp, T, gloss, drate = preprocess_sample(jp, vid, OUT)
        print(f"[{sid}] body{shp} T={T} gloss={gloss}")
        print(f"        검출률 {drate}")
        manifest.append({"id": sid, "n_frames": T, "gloss_seq": gloss})
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n산출 완료 -> {OUT}/ (npz + meta.json + manifest.json)")
