"""CTC 기반 수어 인식기 -- 계획서 2.0/2.3절.

구조: Conv 프론트엔드(시간축 다운샘플) -> Transformer 인코더(패딩+마스크) -> CTC head.

D-3(파라메트릭 설계) 준수: vocab_size는 생성자 인자로만 받는다. 어휘 수를 하드코딩하지
않아서, Phase 0 실측 결과가 몇이 나오든 이 클래스는 그대로 재사용된다.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

# cuDNN 9.2(현재 VM)가 V100(sm70)에서 ConvFrontend의 Conv1d 설정으로 핸들 초기화에
# 실패한다(CUDNN_STATUS_NOT_INITIALIZED, 직접 재현 확인됨) -- cuDNN 끄면 정상 동작.
# 이 모델의 Conv1d는 프론트엔드 2개 층뿐이고 나머지(Transformer)는 cuDNN을 안 쓰므로
# 속도 영향은 미미하다.
torch.backends.cudnn.enabled = False


def conv1d_out_len(in_len: torch.Tensor, kernel: int, stride: int, padding: int) -> torch.Tensor:
    """Conv1d 출력 길이 공식. 배치의 각 샘플 길이(패딩 제외 실길이)에 적용."""
    return torch.div(in_len + 2 * padding - kernel, stride, rounding_mode="floor") + 1


class ConvFrontend(nn.Module):
    """시간축을 다운샘플하며 국소 움직임 패턴을 포착 (계획서 2.0절).

    참고 논문의 4배 다운샘플은 ~30프레임 고립단어 기준이라 우리 데이터(글로스
    4~14프레임)에 그대로 못 가져온다 -- downsample_layers를 조정 가능하게 둔다.
    """

    def __init__(self, in_dim: int, hidden_dim: int, downsample_layers: int = 2, kernel_size: int = 5):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = 2
        self.padding = kernel_size // 2
        self.downsample_layers = downsample_layers

        blocks = []
        c_in = in_dim
        for _ in range(downsample_layers):
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(c_in, hidden_dim, kernel_size=kernel_size, stride=self.stride, padding=self.padding),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                )
            )
            c_in = hidden_dim
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, in_dim), lengths: (B,) 패딩 제외 실길이 -> (B, T', hidden_dim), (B,)"""
        h = x.transpose(1, 2)  # (B, in_dim, T)
        new_lengths = lengths
        for block in self.blocks:
            h = block(h)
            new_lengths = conv1d_out_len(new_lengths, self.kernel_size, self.stride, self.padding)
        return h.transpose(1, 2), new_lengths  # (B, T', hidden_dim)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


def make_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """lengths: (B,) -> (B, max_len) bool, True=패딩(무시할 위치). Transformer의 src_key_padding_mask 규약."""
    device = lengths.device
    idx = torch.arange(max_len, device=device).unsqueeze(0)  # (1, max_len)
    return idx >= lengths.unsqueeze(1)  # (B, max_len)


class SignCTCRecognizer(nn.Module):
    """전체 인식기: ConvFrontend -> Transformer 인코더 -> CTC head.

    vocab_size: 실제 글로스 어휘 수 (Phase 0 결과에서 런타임에 전달). blank는 이
    클래스가 자동으로 vocab_size번째 인덱스로 추가한다 (출력 = vocab_size + 1).
    """

    def __init__(
        self,
        feature_dim: int,
        vocab_size: int,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        downsample_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.blank_id = vocab_size  # CTC blank = 어휘 뒤에 붙는 마지막 인덱스

        self.frontend = ConvFrontend(feature_dim, d_model, downsample_layers=downsample_layers)
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output_proj = nn.Linear(d_model, vocab_size + 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, feature_dim), lengths: (B,) -> logits (B, T', vocab_size+1), new_lengths (B,)"""
        h, new_lengths = self.frontend(x, lengths)
        h = self.pos_encoding(h)
        mask = make_padding_mask(new_lengths, h.shape[1])
        h = self.encoder(h, src_key_padding_mask=mask)
        logits = self.output_proj(h)
        return logits, new_lengths

    def ctc_loss(
        self, logits: torch.Tensor, out_lengths: torch.Tensor, targets: torch.Tensor, target_lengths: torch.Tensor
    ) -> torch.Tensor:
        """logits: (B, T', V+1), targets: (sum(target_lengths),) 1D 연결된 정답 인덱스.

        CTC 길이 제약(T' >= 라벨 길이)을 벗어나는 배치는 torch가 자체적으로 -inf loss를
        낼 수 있어 zero_infinity=True로 방어한다 (계획서 2.3: 길이 제약 반드시 확인).
        """
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1)  # (T', B, V+1) -- CTCLoss 요구 형태
        loss_fn = nn.CTCLoss(blank=self.blank_id, zero_infinity=True)
        return loss_fn(log_probs, targets, out_lengths, target_lengths)
