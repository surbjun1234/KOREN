"""CTC 인식기 학습용 데이터셋 -- 계획서 2.0/2.1/2.3절.

랜드마크 캐시(Phase 0.5, data/landmarks/*.npz)와 원본 JSON 라벨을 묶어
(features, gloss_index_sequence) 쌍을 만든다. npz 파일명은 이미
`{sentence_id}{view}.npz`(view: ""/"_L"/"_R") 규약이므로 JSON의 id로 대응
캐시를 찾는다 -- 캐시가 아직 없는 문장/뷰는 건너뛴다. Phase 0.5가 스트리밍
방식(추출->삭제 반복)이라 전량 추출을 기다리지 않고 그 시점까지 캐시된 것만으로
바로 학습을 시작할 수 있다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocess.phase0_5_stream import VIEW_SUFFIXES
from src.preprocess.phase0_stats import load_sentence


def build_vocab(data_dir: Path) -> dict[str, int]:
    """data_dir 아래 모든 JSON에서 고유 gloss_id를 모아 인덱스 부여.

    D-3(파라메트릭 설계) 준수: vocab_size를 하드코딩하지 않는다 -- 이 함수
    출력의 길이가 곧 모델 vocab_size가 된다.
    """
    gloss_ids: set[str] = set()
    for json_path in sorted(data_dir.rglob("*.json")):
        data = load_sentence(json_path)
        if data is None:
            continue
        for g in data["_valid_strong"]:
            gloss_ids.add(str(g["gloss_id"]))
    return {g: i for i, g in enumerate(sorted(gloss_ids))}


def save_vocab(vocab: dict[str, int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vocab(path: Path) -> dict[str, int]:
    return json.loads(path.read_text(encoding="utf-8"))


class RecognizerSample:
    __slots__ = ("key", "npz_path", "target")

    def __init__(self, key: str, npz_path: Path, target: list[int]):
        self.key = key
        self.npz_path = npz_path
        self.target = target


def _base_id(key: str) -> str:
    """뷰 접미사(_L/_R) 제거 -- 같은 문장의 세 뷰를 같은 그룹으로 묶기 위함."""
    for suf in ("_L", "_R"):
        if key.endswith(suf):
            return key[: -len(suf)]
    return key


def build_samples(data_dir: Path, landmarks_dir: Path, vocab: dict[str, int]) -> list[RecognizerSample]:
    """랜드마크 캐시가 이미 존재하는 (문장, 뷰) 조합만 학습 샘플로 수집."""
    samples: list[RecognizerSample] = []
    for json_path in sorted(data_dir.rglob("*.json")):
        data = load_sentence(json_path)
        if data is None:
            continue
        sentence_id = data.get("id") or json_path.stem
        gestures = sorted(data["_valid_strong"], key=lambda g: float(g["start"]))
        target = [vocab[str(g["gloss_id"])] for g in gestures if str(g["gloss_id"]) in vocab]
        if not target:
            continue
        for view in VIEW_SUFFIXES:
            npz_path = landmarks_dir / f"{sentence_id}{view}.npz"
            if npz_path.exists():
                samples.append(RecognizerSample(f"{sentence_id}{view}", npz_path, target))
    return samples


def split_by_sentence(
    samples: list[RecognizerSample], val_ratio: float = 0.1, seed: int = 0
) -> tuple[list[RecognizerSample], list[RecognizerSample]]:
    """sentence_id 단위로 train/val 분할 (계획서 4.1: "문장 단위로만 분리").

    L/R/중앙은 같은 문장 내용이라 접미사 무시하고 같은 그룹으로 묶어야 한다 --
    안 그러면 같은 문장이 train/val에 걸쳐 사실상 누출된다.
    """
    import random

    base_ids = sorted({_base_id(s.key) for s in samples})
    rng = random.Random(seed)
    rng.shuffle(base_ids)
    n_val = int(len(base_ids) * val_ratio) if len(base_ids) > 1 else 0
    val_ids = set(base_ids[:n_val])

    train, val = [], []
    for s in samples:
        (val if _base_id(s.key) in val_ids else train).append(s)
    return train, val


def compute_feature_stats(samples: list[RecognizerSample]) -> tuple[np.ndarray, np.ndarray]:
    """train split 프레임 전체의 채널별 mean/std (계획서 2.1-5: 학습 통계로만 산출,
    누출 방지 위해 val/test엔 이 통계를 그대로 적용한다)."""
    total_sum = None
    total_sq = None
    total_n = 0
    for s in samples:
        with np.load(s.npz_path) as npz:
            feats = np.nan_to_num(npz["features"].astype(np.float64), nan=0.0)
        if total_sum is None:
            total_sum = np.zeros(feats.shape[1], dtype=np.float64)
            total_sq = np.zeros(feats.shape[1], dtype=np.float64)
        total_sum += feats.sum(axis=0)
        total_sq += (feats**2).sum(axis=0)
        total_n += feats.shape[0]

    mean = total_sum / total_n
    var = total_sq / total_n - mean**2
    std = np.sqrt(np.clip(var, 1e-8, None))
    return mean.astype(np.float32), std.astype(np.float32)


class RecognizerDataset(Dataset):
    def __init__(
        self,
        samples: list[RecognizerSample],
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ):
        self.samples = samples
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        with np.load(sample.npz_path) as npz:
            features = npz["features"].astype(np.float32)
        # normalize.py는 임계치(MAX_GAP_FRAMES) 넘는 결측 구간을 보간하지 않고 NaN으로 남긴다
        # (계획서 2.1-2) -- 학습 입력에선 0으로 취급한다. z-score 통계에도 동일하게 적용해야
        # 채널 평균이 NaN으로 오염되지 않는다(compute_feature_stats에서도 nan_to_num).
        features = np.nan_to_num(features, nan=0.0)
        if self.mean is not None:
            features = (features - self.mean) / self.std
        return {
            "features": torch.from_numpy(features),
            "target": torch.tensor(sample.target, dtype=torch.long),
        }


def collate_fn(batch: list[dict]) -> dict:
    """가변 길이 프레임 시퀀스를 패딩. targets는 nn.CTCLoss 규약대로 1D로 이어붙인다."""
    lengths = torch.tensor([b["features"].shape[0] for b in batch], dtype=torch.long)
    max_len = int(lengths.max())
    feature_dim = batch[0]["features"].shape[1]
    padded = torch.zeros(len(batch), max_len, feature_dim, dtype=torch.float32)
    for i, b in enumerate(batch):
        t = b["features"].shape[0]
        padded[i, :t] = b["features"]

    target_lengths = torch.tensor([b["target"].shape[0] for b in batch], dtype=torch.long)
    targets = torch.cat([b["target"] for b in batch])

    return {
        "features": padded,
        "lengths": lengths,
        "targets": targets,
        "target_lengths": target_lengths,
    }
