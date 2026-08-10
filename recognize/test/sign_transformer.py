"""
수어 인식용 Transformer Encoder 모델 + 공용 유틸.

[연속 수어 인식 개편]
- T_FIXED 16 -> 40: 실시간 슬라이딩 윈도우(40프레임@30fps=1.33s)와 학습 입력 통일.
  학습 샘플 = 이전 글로스(문맥) + 현재 글로스(뒤 글로스는 미포함, 꼬리 정렬).
  내용이 40프레임을 넘으면 시간축 압축(리샘플), 모자라면 앞쪽 edge-pad.
- Attention Pooling 기본: 윈도우 안에 글로스+문맥이 섞이므로
  "어느 프레임이 판별적인가"를 학습하는 풀링이 mean보다 적합.
- NMS(비수지) 멀티태스크 헤드: JSON의 8종 비수지 라벨을 보조 손실로 사용.
- forward_all()이 프레임별 인코더 출력을 함께 반환 -> 추후 프레임 단위
  Boundary Detection 헤드를 붙이기 쉬운 구조 (아래 주석 참조).
"""

import math
import numpy as np
import torch
import torch.nn as nn

T_FIXED = 40      # 슬라이딩 윈도우 길이 (프레임, 30fps 기준 1.33s)
FEAT_DIM = 560    # 기본값. 실제 차원은 체크포인트/데이터에서 읽음
N_NMS = 8         # 비수지 카테고리 수 (Mmo,Hno,Mo1,Hs,EBf,Mctr,Ci,Ebu)


# ---------------------------------------------------------------------------
# 시퀀스 길이 정규화 (선형 보간 리샘플)
# ---------------------------------------------------------------------------
def resample_clip(feat, t_out=T_FIXED):
    """(T,D) -> (t_out,D) 시간축 선형 보간."""
    T = feat.shape[0]
    if T == t_out:
        return feat.astype(np.float32)
    src = np.linspace(0.0, T - 1, t_out)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo)[:, None].astype(np.float32)
    return ((1 - w) * feat[lo] + w * feat[hi]).astype(np.float32)


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=128):   # T_FIXED=80 수용 위해 128로 확대
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d)

    def forward(self, x):                            # x (B,T,d)
        return x + self.pe[:, : x.size(1)]


class AttentionPool(nn.Module):
    """학습형 쿼리 어텐션 풀링.
    80프레임 윈도우엔 글로스 + 전이 + 이전 단어 꼬리가 섞이므로
    판별 프레임에 집중하는 풀링이 필수 (mean은 문맥에 희석됨)."""

    def __init__(self, d_model):
        super().__init__()
        self.q = nn.Parameter(torch.randn(d_model) * 0.02)
        self.scale = d_model ** -0.5

    def forward(self, h):                       # h (B,T,d)
        score = (h @ self.q) * self.scale        # (B,T)
        w = torch.softmax(score, dim=1)
        return (w.unsqueeze(-1) * h).sum(dim=1)  # (B,d)


class SignTransformer(nn.Module):
    """구조: [Shape/Motion/Context 브랜치 proj -> Fusion] -> PE -> Encoder x2
              -> [프레임 상태 h] -> attn pool -> gloss / nms 헤드
              h -> (추후) boundary 헤드: 프레임별 경계 확률

    [변경 이유] 정적 수어 인식 강화: 손모양(Shape)과 움직임(Motion) 특징을
    분리 투영 후 융합. 단일 proj에서는 차원이 큰 모션 블록(196d)이 표현을
    지배해 정적 수어(모션≈0)가 묻힘. 브랜치 분리로 shape에 독립 용량을
    보장하고, --ablate로 브랜치별 기여도 측정(ablation)이 쉬움.
    branches=None이면 기존 단일 proj (구 체크포인트 호환).

    Boundary Detection 추가 방법: self.boundary_head = nn.Linear(d_model, 1)
    을 만들고 forward_all()의 frames 출력에 적용하면 됨 (구조 변경 불필요)."""

    @staticmethod
    def _slices_dim(slices):
        return sum(b - a for a, b in slices)

    def __init__(self, num_classes, feat_dim=FEAT_DIM,
                 d_model=128, nhead=8, num_layers=2, dim_ff=256, dropout=0.2,
                 pool="attn", n_nms=N_NMS, branches=None):
        super().__init__()
        self.branches = branches
        if branches:
            sh_d = self._slices_dim(branches["shape"])
            mo_d = self._slices_dim(branches["motion"])
            ctx_d = self._slices_dim(branches["context"])
            # shape 브랜치에 motion과 동등 이상 용량 배분 (기존엔 36d vs 196d)
            self.proj_shape = nn.Linear(sh_d, d_model // 2)
            self.proj_motion = nn.Linear(mo_d, d_model // 4)
            self.proj_ctx = nn.Linear(ctx_d, d_model)
            self.fuse = nn.Sequential(
                nn.Linear(d_model + d_model // 2 + d_model // 4, d_model),
                nn.LayerNorm(d_model), nn.GELU())
            self.proj = None
        else:
            self.proj = nn.Sequential(
                nn.Linear(feat_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        # [변경 이유] Mean Pool 제거 -> Attention Pool 고정.
        # 연속 인식 윈도우엔 문맥이 섞여 mean은 신호 희석. pool 인자는
        # 기존 체크포인트 로드 호환을 위해 시그니처만 유지.
        self.pool_kind = "attn"
        self.attn_pool = AttentionPool(d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout),
            nn.Linear(d_model, num_classes))
        # 비수지 멀티태스크 헤드: 글로스와 비수지를 함께 배우면
        # 얼굴 특징이 노이즈가 아니라 신호로 학습됨
        self.nms_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout),
            nn.Linear(d_model, n_nms))
        # [변경 이유] Boundary Head 활성화 (#6 최소 해결책): 프레임별
        # '현재(꼬리) 글로스 내부인가' 확률을 보조 학습. gloss_start/end
        # 프레임 라벨 사용 -> 인코더가 시간 정렬 표현을 학습하도록 강제.
        self.boundary_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def _pool(self, h):
        return self.attn_pool(h)

    @staticmethod
    def _gather(x, slices):
        return torch.cat([x[..., a:b] for a, b in slices], dim=-1)

    def _embed(self, x):
        """브랜치 분리 투영 -> 융합 (branches 없으면 단일 proj)."""
        if self.branches:
            e = torch.cat([
                self.proj_ctx(self._gather(x, self.branches["context"])),
                self.proj_shape(self._gather(x, self.branches["shape"])),
                self.proj_motion(self._gather(x, self.branches["motion"])),
            ], dim=-1)
            return self.fuse(e)
        return self.proj(x)

    def forward_all(self, x):      # x (B,T,feat_dim)
        h = self.encoder(self.pos(self._embed(x)))   # (B,T,d) 프레임 상태
        pooled = self._pool(h)
        out = {"gloss": self.head(pooled),
               "nms": self.nms_head(pooled),
               "frames": h}                          # boundary 헤드용
        if self.boundary_head is not None:
            out["boundary"] = self.boundary_head(h).squeeze(-1)  # (B,T)
        return out

    def forward(self, x):
        """기존 코드 호환: gloss 로짓만 반환."""
        return self.forward_all(x)["gloss"]


# ---------------------------------------------------------------------------
# 체크포인트 저장/로드 (모델 + 어휘 + 정규화 통계를 한 파일에)
# ---------------------------------------------------------------------------
def save_checkpoint(path, model, gloss_to_id, mean, std, zero_cols=None):
    torch.save({
        "state_dict": model.state_dict(),
        "gloss_to_id": gloss_to_id,
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "t_fixed": T_FIXED, "feat_dim": mean.shape[0],
        "pool": model.pool_kind,
        "n_nms": model.nms_head[-1].out_features,
        "branches": model.branches,      # 브랜치 구조 복원용
        "zero_cols": zero_cols,          # ablation 시 0으로 둘 특징 컬럼
    }, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = SignTransformer(num_classes=len(ck["gloss_to_id"]),
                            feat_dim=ck.get("feat_dim", FEAT_DIM),
                            pool=ck.get("pool", "attn"),
                            n_nms=ck.get("n_nms", N_NMS),
                            branches=ck.get("branches"))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    id_to_gloss = {v: k for k, v in ck["gloss_to_id"].items()}
    return (model, ck["gloss_to_id"], id_to_gloss, ck["mean"], ck["std"],
            ck.get("zero_cols"))


def normalize(feat, mean, std):
    return (feat - mean) / (std + 1e-6)
