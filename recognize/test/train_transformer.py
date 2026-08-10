"""
형태소별 클립 -> 연속 인식용 Transformer 학습.

[연속 수어 인식 개편]
- 학습 샘플 = 이전 글로스(문맥) + 현재 글로스, 글로스 끝을 윈도우(T_FIXED=40)
  꼬리에 정렬. 내용이 40프레임 초과 시 시간축 압축, 미달 시 앞쪽 edge-pad.
  -> 실시간 슬라이딩 윈도우("현재 단어는 항상 꼬리")와 학습 분포 일치.
- 멀티태스크: gloss 분류(주) + NMS 비수지 8종 멀티라벨(보조, 가중 0.2).
  얼굴 특징이 노이즈가 아닌 신호로 학습되도록 유도.
- 증강은 전부 랜드마크(좌표) 수준에서 수행하고 각도/법선/거리/속도/가속도는
  증강 후 재계산 (좌우 반전은 수어 언어적 의미 파괴로 사용하지 않음).

증강 목록 (전부 좌표 수준)
  Speed Perturbation(0.8~1.2) / Time Warp / Temporal Shift / Random Frame Drop
  Random Frame Masking / Gaussian Coordinate Noise / Coordinate Jitter
  Rotation(±5°) / Scale(0.9~1.1) / Translation / 랜드마크 Occlusion
  / 손 검출 실패 모사(hold + zero)
"""

import csv
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sign_transformer import (
    SignTransformer, resample_clip, save_checkpoint, T_FIXED)
from preprocess_gloss_clips import (
    build_frame_features, BODY_DIM, FACE_DIM, FEAT_LAYOUT, FEAT_DIM, BLANK)
from preprocess_ksl_2025 import BODY_N, FACE_N

# 브랜치 정의: Shape(손모양) / Motion(움직임) / Context(위치·얼굴·기타)
# [변경 이유] 정적 수어 강화 — 모델이 브랜치별로 분리 투영, ablation 용이
BRANCHES = {
    "shape": [FEAT_LAYOUT["joint_angles"], FEAT_LAYOUT["palm_normal"],
              FEAT_LAYOUT["hand_shape"]],
    "motion": [FEAT_LAYOUT["velocity"], FEAT_LAYOUT["acceleration"]],
    "context": [FEAT_LAYOUT["body_xyz"], FEAT_LAYOUT["face_xy"],
                FEAT_LAYOUT["rel_dist"], FEAT_LAYOUT["det_flags"]],
}


def _cols(slices):
    out = []
    for a, b in slices:
        out.extend(range(a, b))
    return out


# ---------------------------------------------------------------------------
# 데이터셋
# ---------------------------------------------------------------------------
def load_manifest(root):
    with open(f"{root}/manifest.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with open(f"{root}/gloss_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)["gloss_to_id"]
    return rows, vocab


def _resample_coords(body, face, conf, t2):
    """좌표/마스크를 t2 프레임으로 리샘플 (선형 보간, conf는 임계 이진화)."""
    T = body.shape[0]
    body = resample_clip(body.reshape(T, -1), t2).reshape(t2, BODY_N, 3)
    face = resample_clip(face.reshape(T, -1), t2).reshape(t2, FACE_N, 2)
    conf = (resample_clip(conf, t2) > 0.5).astype(np.float32)
    return body, face, conf


class GlossClipDataset(Dataset):
    def __init__(self, root, rows, vocab, mean=None, std=None, augment=False,
                 zero_cols=None):
        self.root, self.rows, self.vocab = root, rows, vocab
        self.mean, self.std, self.augment = mean, std, augment
        self.zero_cols = zero_cols   # ablation: 해당 특징 컬럼을 0으로

    def __len__(self):
        return len(self.rows)

    # -- 시간축 증강 (gloss 위치 gs/ge 함께 리매핑) ---------------------------
    def _temporal_augs(self, body, face, conf, gs, ge):
        T = body.shape[0]
        # 0) 저fps 모사: 웹캠(6~15fps)처럼 프레임을 솎아낸 뒤 선형 보간 복원.
        #    실시간 30fps 리샘플이 만드는 '보간된 희박 입력' 분포를 학습시켜
        #    짧은 동작(나이:3살, 후배1 등)의 웹캠 인식 실패를 완화.
        if np.random.rand() < 0.5 and T > 8:
            k = np.random.uniform(2.0, 5.0)          # 30fps -> 6~15fps 상당
            t_low = max(int(round(T / k)), 4)
            body, face, conf = _resample_coords(body, face, conf, t_low)
            body, face, conf = _resample_coords(body, face, conf, T)
            # gs/ge는 다운->업으로 원위치 (리매핑 불필요)
        # 1) Speed Perturbation 0.8~1.2
        if np.random.rand() < 0.7:
            f = np.random.uniform(0.8, 1.2)
            t2 = max(int(round(T * f)), 6)
            body, face, conf = _resample_coords(body, face, conf, t2)
            gs, ge = int(gs * t2 / T), min(int(ge * t2 / T), t2 - 1)
            T = t2
        # 2) Time Warp: 시간축을 부드럽게 비선형 왜곡 (동작 내 속도 변화 모사)
        if np.random.rand() < 0.5 and T > 8:
            anchors_out = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
            anchors_in = anchors_out + np.random.uniform(-0.08, 0.08, 5)
            anchors_in[0], anchors_in[-1] = 0.0, 1.0
            anchors_in = np.maximum.accumulate(anchors_in)   # 단조 유지
            src = np.interp(np.linspace(0, 1, T), anchors_out, anchors_in) * (T - 1)
            lo = np.floor(src).astype(int)
            hi = np.minimum(lo + 1, T - 1)
            w = (src - lo).astype(np.float32)
            def warp(a):
                fl = a.reshape(T, -1)
                out = (1 - w)[:, None] * fl[lo] + w[:, None] * fl[hi]
                return out.reshape(a.shape).astype(np.float32)
            body, face = warp(body), warp(face)
            conf = (warp(conf) > 0.5).astype(np.float32)
            gs = int(np.clip(np.searchsorted(src, gs), 0, T - 1))
            ge = int(np.clip(np.searchsorted(src, ge), gs, T - 1))
        # 3) Random Frame Drop (글로스 구간은 60% 이상 보존)
        if np.random.rand() < 0.3 and T > 10:
            keep = np.random.rand(T) > 0.08
            keep[0] = True
            if keep[gs:ge + 1].sum() >= max(3, int((ge - gs + 1) * 0.6)):
                idx = np.where(keep)[0]
                body, face, conf = body[idx], face[idx], conf[idx]
                gs = int(np.searchsorted(idx, gs))
                ge = max(int(np.searchsorted(idx, ge, side="right")) - 1, gs)
        return body, face, conf, gs, ge

    # -- 기하 증강 (시간축 무관, gs/ge 불변) ---------------------------------
    def _geometric_augs(self, body, face, conf):
        # 4) Rotation ±5° (어깨중심 좌표계 원점 기준 xy 회전)
        if np.random.rand() < 0.5:
            th = np.deg2rad(np.random.uniform(-5, 5))
            c, s = np.cos(th), np.sin(th)
            for arr in (body, face):
                x, y = arr[..., 0].copy(), arr[..., 1].copy()
                arr[..., 0] = c * x - s * y
                arr[..., 1] = s * x + c * y
        # 5) Scale 0.9~1.1 + Translation ±0.1 (카메라 프레이밍 차이)
        if np.random.rand() < 0.7:
            sc = np.random.uniform(0.9, 1.1)
            dx, dy = np.random.uniform(-0.1, 0.1, 2)
            body[..., 0] = body[..., 0] * sc + dx
            body[..., 1] = body[..., 1] * sc + dy
            body[..., 2] *= sc
            face[..., 0] = face[..., 0] * sc + dx
            face[..., 1] = face[..., 1] * sc + dy
        # 6) Gaussian Coordinate Noise: 랜드마크별 고정 오프셋 (개인차/보정오차)
        if np.random.rand() < 0.5:
            body += np.random.normal(0, 0.005, (1,) + body.shape[1:]
                                     ).astype(np.float32)
            face += np.random.normal(0, 0.005, (1,) + face.shape[1:]
                                     ).astype(np.float32)
        # 7) Coordinate Jitter: 프레임 독립 노이즈 (웹캠 랜드마크 떨림 모사)
        if np.random.rand() < 0.8:
            sig = np.random.uniform(0.003, 0.015)
            body += (np.random.normal(0, sig, body.shape).astype(np.float32)
                     * conf[..., None])
            face += np.random.normal(0, sig * 0.5, face.shape).astype(np.float32)
        return body, face, conf

    # -- 윈도우 배치: 글로스 끝을 꼬리에 정렬, 초과 시 압축 ------------------
    # [변경 이유] boundary head 학습을 위해 윈도우 내 글로스 위치(gs,ge)를
    # 함께 반환 (프레임별 '글로스 내부' 타깃 생성용)
    def _make_window(self, body, face, conf, gs, ge):
        T = body.shape[0]
        # Temporal Shift: 앞 문맥을 임의로 잘라 글로스의 윈도우 내 위치 변화
        if self.augment and gs > 2 and np.random.rand() < 0.5:
            cut = np.random.randint(0, gs)
            body, face, conf = body[cut:], face[cut:], conf[cut:]
            gs, ge = gs - cut, ge - cut
            T = body.shape[0]
        # 뒤 글로스 미포함 원칙: 글로스 끝 + 소량 여유까지만 사용.
        # [변경 이유] 일부 샘플은 글로스 60~100% '진행 중' 시점에서 끝나는
        # prefix 윈도우로 구성 -> 글로스 완료 전 윈도우가 blank로 흡수되어
        # 첫 단어를 놓치는 문제(970 실측) 방지.
        if self.augment and np.random.rand() < 0.3 and ge - gs >= 5:
            end = gs + int((ge - gs) * np.random.uniform(0.6, 1.0))
        else:
            tail = np.random.randint(0, 4) if self.augment else 2
            end = min(ge + tail, T - 1)
        ge = min(ge, end)   # boundary 타깃도 윈도우 내로 클램프
        body, face, conf = body[:end + 1], face[:end + 1], conf[:end + 1]
        L = body.shape[0]
        if L > T_FIXED:
            # 내용이 윈도우보다 길면 시간축 압축 (사용자 지정 정책)
            scale = T_FIXED / L
            body, face, conf = _resample_coords(body, face, conf, T_FIXED)
            gs = int(gs * scale)
            ge = min(int(ge * scale), T_FIXED - 1)
        elif L < T_FIXED:
            # 모자라면 앞쪽 edge-pad (첫 프레임 복제 = 대기 자세 유지와 유사)
            pad = T_FIXED - L
            body = np.concatenate([np.repeat(body[:1], pad, 0), body], 0)
            face = np.concatenate([np.repeat(face[:1], pad, 0), face], 0)
            conf = np.concatenate([np.repeat(conf[:1], pad, 0), conf], 0)
            gs, ge = gs + pad, ge + pad
        return body, face, conf, gs, ge

    # -- 윈도우 내 가림/마스킹 증강 ------------------------------------------
    def _occlusion_augs(self, body, face, conf, gs, ge):
        T = body.shape[0]
        # 8) Random Frame Masking: hold(이전 프레임 복제) 또는 zero(검출 실패)
        if np.random.rand() < 0.3:
            k = np.random.randint(1, max(T // 8, 2))
            idx = np.random.choice(np.arange(1, T), k, replace=False)
            if np.random.rand() < 0.5:
                body[idx] = body[idx - 1]
            else:
                body[idx] = 0.0
                conf[idx] = 0.0
        # 9) 손 hold 스팬: 실시간 hold-last와 동일 패턴 (겹침 통과)
        if np.random.rand() < 0.3 and T > 6:
            hs = slice(0, 21) if np.random.rand() < 0.5 else slice(21, 42)
            a = np.random.randint(0, T - 3)
            b = min(a + np.random.randint(2, max(T // 3, 3)), T)
            body[a:b, hs] = body[a, hs]
        # 10) 손 완전 소실 스팬 (hold 초과, 좌표 0 + det 플래그 0)
        if np.random.rand() < 0.2 and T > 6:
            hs = slice(0, 21) if np.random.rand() < 0.5 else slice(21, 42)
            a = np.random.randint(0, T - 2)
            b = min(a + np.random.randint(2, max(T // 3, 3)), T)
            body[a:b, hs] = 0.0
            conf[a:b, hs] = 0.0
        # 11) 랜드마크 Occlusion: 임의 점 부분집합이 임의 구간 동안 가려짐
        if np.random.rand() < 0.2 and T > 6:
            n_pts = np.random.randint(3, BODY_N // 4)
            pts = np.random.choice(BODY_N, n_pts, replace=False)
            a = np.random.randint(0, T - 2)
            b = min(a + np.random.randint(2, max(T // 3, 3)), T)
            body[a:b][:, pts] = 0.0
            conf[a:b][:, pts] = 0.0
        # 12) Static Frame Hold: 마지막 글로스 프레임을 꼬리에 반복
        #     [변경 이유] 모션 단서를 제거한 샘플로 '손모양만으로' 분류를
        #     강제 -> 정적 수어 판별력 학습. 사용자가 수어를 유지(hold)하는
        #     실사용 패턴과도 일치.
        if np.random.rand() < 0.25 and T > 8:
            k = np.random.randint(3, max(T // 3, 4))
            for arr in (body, face, conf):
                arr[:-k] = arr[k:].copy()
                arr[-k:] = arr[-k - 1]
            # boundary 타깃도 함께 이동. 글로스 끝이 꼬리 근처였다면
            # hold 프레임 = 글로스 유지이므로 끝을 꼬리까지 연장
            extend = ge >= T - k - 4
            gs, ge = max(gs - k, 0), max(ge - k, 0)
            if extend:
                ge = T - 1
        # 13) 손가락 미세 노이즈: 손끝/관절만 아주 작은 독립 노이즈
        #     (손모양 특징이 미세 트래킹 오차에 과민해지지 않도록)
        if np.random.rand() < 0.4:
            sig = np.random.uniform(0.001, 0.005)
            noise = np.random.normal(0, sig, (T, 42, 3)).astype(np.float32)
            body[:, :42] += noise * conf[:, :42, None]
        # 14) 비우세손 전체 비활성 모사 (윈도우 전체)
        #     [변경 이유] 학습 영상은 한손 수어(나이:3살 등) 중에도 비우세손이
        #     직전 수어를 든 채 촬영됨 -> 모델이 '비우세손 상태'까지 문맥으로
        #     학습. 실사용자는 비우세손을 내리고 수어하므로 특징 불일치 발생.
        #     비우세손을 통째로 제거한 샘플로 '우세손만으로' 판별을 강제.
        if np.random.rand() < 0.25:
            body[:, 21:42] = 0.0
            conf[:, 21:42] = 0.0
        return body, conf, gs, ge

    def __getitem__(self, i):
        r = self.rows[i]
        z = np.load(f"{self.root}/{r['file']}")
        feat = z["feat"].astype(np.float32)
        conf = z["conf"].astype(np.float32)
        T = feat.shape[0]
        body = feat[:, :BODY_DIM].reshape(T, BODY_N, 3).copy()
        face = feat[:, BODY_DIM:BODY_DIM + FACE_DIM].reshape(T, FACE_N, 2).copy()
        gs, ge = int(r["gloss_start"]), int(r["gloss_end"])

        # NMS 타깃: 글로스 구간 내 존재 여부 (시간 증강과 무관하므로 먼저 계산)
        nms_target = z["nms"][gs:ge + 1].max(0).astype(np.float32)

        if self.augment:
            body, face, conf, gs, ge = self._temporal_augs(body, face, conf, gs, ge)
            body, face, conf = self._geometric_augs(body, face, conf)
        body, face, conf, gs, ge = self._make_window(body, face, conf, gs, ge)
        if self.augment:
            body, conf, gs, ge = self._occlusion_augs(body, face, conf, gs, ge)

        # boundary 타깃: 프레임별 '현재(꼬리) 글로스 내부' 여부.
        # blank 클립은 전 구간 0 (전이/대기 = 글로스 아님)
        boundary = np.zeros(T_FIXED, np.float32)
        if r["gloss_id"] != BLANK:
            boundary[max(gs, 0):min(ge, T_FIXED - 1) + 1] = 1.0

        # 증강 후 파생 특징(각도/법선/거리/손모양/속도/가속도/det) 재계산
        feat = build_frame_features(
            body.astype(np.float32), face.astype(np.float32), conf)
        if self.mean is not None:
            feat = (feat - self.mean) / (self.std + 1e-6)
        if self.zero_cols is not None:
            feat[:, self.zero_cols] = 0.0   # ablation: 브랜치 기여도 측정
        label = self.vocab[r["gloss_id"]]
        return (torch.from_numpy(feat), label,
                torch.from_numpy(nms_target), torch.from_numpy(boundary))


def compute_stats(root, rows):
    """학습 rows 전체 프레임에 대한 Z-score 통계.

    [변경 이유] 학습 데이터에서 상수인 차원(예: 스튜디오에선 항상 1인
    비우세손 det 플래그)은 std=0 -> (x-mean)/1e-6 이 ±1e6 폭발.
    실사용에서 손을 내리면 이 차원이 변해 인코더를 포화시켜 모델이
    입력 전체를 무시하는 치명적 버그(실측). 상수 차원은 std=1로 두어
    비정규화 통과시킨다.
    """
    acc = []
    for r in rows:
        acc.append(np.load(f"{root}/{r['file']}")["feat"])
    allf = np.concatenate(acc, axis=0)
    mean = allf.mean(0).astype(np.float32)
    std = allf.std(0).astype(np.float32)
    std[std < 1e-4] = 1.0
    return mean, std


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="preprocessed_gloss")
    ap.add_argument("--out", default="sign_model.pt")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-view", default="C",
                    help="검증에 쓸 시점 (기본: 정면 C, 학습은 L/R). "
                         "'none'이면 전 데이터 학습 (실전 배포용)")
    # [변경 이유] Mean Pool 제거 -> Attention Pool 고정이라 --pool 옵션 삭제
    ap.add_argument("--nms-weight", type=float, default=0.2,
                    help="비수지 멀티태스크 보조 손실 가중")
    ap.add_argument("--ablate", default="none", choices=["none", "shape", "motion"],
                    help="브랜치 기여도 측정: 해당 특징 컬럼을 0으로")
    ap.add_argument("--motion-weight", type=float, default=0.7,
                    help="속도/가속도 블록 다운웨이트 (정적 수어 강화)")
    ap.add_argument("--single-proj", action="store_true",
                    help="브랜치 분리 없이 단일 투영 (구조 ablation용)")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)

    rows, vocab = load_manifest(args.data)
    train_rows = [r for r in rows if r["view"] != args.val_view]
    val_rows = [r for r in rows if r["view"] == args.val_view]
    print(f"클래스 {len(vocab)}종 | 학습 {len(train_rows)}클립 (view!={args.val_view})"
          f" | 검증 {len(val_rows)}클립 (view={args.val_view})"
          f" | T_FIXED={T_FIXED} pool=attn ablate={args.ablate}")

    mean, std = compute_stats(args.data, train_rows)
    # [변경 이유] 모션 블록(196d, 35%)이 z-score 후 표현을 지배해 정적 수어가
    # 묻힘 -> 속도/가속도 std를 키워(값 축소) 비중 감소. std에 폴딩하므로
    # 추론 코드는 무수정.
    if args.motion_weight != 1.0:
        std[_cols(BRANCHES["motion"])] /= args.motion_weight

    zero_cols = None if args.ablate == "none" else _cols(BRANCHES[args.ablate])

    tr_ds = GlossClipDataset(args.data, train_rows, vocab, mean, std,
                             augment=True, zero_cols=zero_cols)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=True)
    if val_rows:
        va_ds = GlossClipDataset(args.data, val_rows, vocab, mean, std,
                                 augment=False, zero_cols=zero_cols)
        va_dl = DataLoader(va_ds, batch_size=args.batch)
    else:
        # 전 데이터 학습 시: 증강 없는 학습 클립 정확도로 최적 상태 선택
        # (증강 하의 train acc는 난이도 노이즈가 커서 선택 기준으로 부적합)
        va_ds = GlossClipDataset(args.data, train_rows, vocab, mean, std,
                                 augment=False, zero_cols=zero_cols)
        va_dl = DataLoader(va_ds, batch_size=args.batch)

    model = SignTransformer(num_classes=len(vocab),
                            feat_dim=mean.shape[0],
                            branches=None if args.single_proj else BRANCHES)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    # blank는 클립 수가 글로스보다 많아 CE를 지배할 수 있음 -> 가중 0.4
    ce_weight = torch.ones(len(vocab))
    if BLANK in vocab:
        ce_weight[vocab[BLANK]] = 0.4
    crit = nn.CrossEntropyLoss(label_smoothing=0.1, weight=ce_weight)
    crit_nms = nn.BCEWithLogitsLoss()
    crit_bd = nn.BCEWithLogitsLoss()   # boundary head 보조 손실

    best_acc, best_state = 0.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y, nms_t, bd_t in tr_dl:
            opt.zero_grad()
            out = model.forward_all(x)
            loss = (crit(out["gloss"], y)
                    + args.nms_weight * crit_nms(out["nms"], nms_t)
                    + 0.2 * crit_bd(out["boundary"], bd_t))
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tc += (out["gloss"].argmax(1) == y).sum().item()
            tn += len(y)
        sched.step()

        model.eval()
        vc, vn = 0, 0
        with torch.no_grad():
            for x, y, _, _ in va_dl:
                vc += (model(x).argmax(1) == y).sum().item()
                vn += len(y)
        va = vc / max(vn, 1)
        if va >= best_acc:
            best_acc = va
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 25 == 0 or ep == 1:
            tag = "val" if val_rows else "clean(전체)"
            print(f"ep{ep:4d}  train loss {tl/tn:.3f} acc {tc/tn:.3f}"
                  f" | {tag} acc {va:.3f} (best {best_acc:.3f})")

    model.load_state_dict(best_state)
    save_checkpoint(args.out, model, vocab, mean, std, zero_cols=zero_cols)
    print(f"\n최고 정확도 {best_acc:.3f} -> {args.out} 저장 완료")

    # 검증셋 상세 (정면 시점 각 클립 예측)
    model.eval()
    id2g = {v: k for k, v in vocab.items()}
    if val_rows:
        print("\n[정면 검증셋 클립별 예측]")
        with torch.no_grad():
            for i, r in enumerate(val_rows):
                x, y, _, _ = va_ds[i]
                prob = torch.softmax(model(x[None]), -1)[0]
                top = prob.argmax().item()
                mark = "O" if id2g[top] == r["gloss_id"] else "X"
                print(f"  {mark} 정답 {r['gloss_id']:<10} -> 예측 {id2g[top]:<10}"
                      f" ({prob[top]:.2f})")


if __name__ == "__main__":
    main()
