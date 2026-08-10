"""recognizer 학습 데이터 배선 스모크 테스트 -- src/recognizer/dataset.py, train.py.

예시/ 3문장으로 vocab 구축->샘플 수집->train/val split->z-score->collate가
실제 CTC forward/backward까지 끊기지 않고 연결되는지 확인한다. 예시/ 원본은
건드리지 않고(process_and_delete가 소스 영상을 지우므로) 임시 폴더에 복사해 추출한다.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.preprocess.phase0_5_stream import local_json_paths
from src.preprocess.phase0_5_stream import run as extract_run
from src.recognizer.dataset import (
    RecognizerDataset,
    build_samples,
    build_vocab,
    collate_fn,
    compute_feature_stats,
    split_by_sentence,
)
from src.recognizer.model import SignCTCRecognizer

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "예시"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        video_copy_dir = tmp_path / "src"
        landmarks_dir = tmp_path / "landmarks"
        video_copy_dir.mkdir()
        for f in DATA_DIR.iterdir():
            shutil.copy2(f, video_copy_dir / f.name)

        print("=== 1. 로컬 폴더 -> 랜드마크 추출(process_and_delete 재사용) ===")
        json_paths = local_json_paths(video_copy_dir)
        extract_run(json_paths, landmarks_dir, tmp_path / "manifest.jsonl")
        n_cached = len(list(landmarks_dir.glob("*.npz")))
        assert n_cached > 0, "npz 캐시가 하나도 안 생김"
        print(f"OK: npz 캐시 {n_cached}개")

        print("\n=== 2. vocab / 샘플 수집 / split / z-score ===")
        vocab = build_vocab(DATA_DIR)
        samples = build_samples(DATA_DIR, landmarks_dir, vocab)
        assert samples, "샘플 0개"
        train_samples, val_samples = split_by_sentence(samples, val_ratio=0.34, seed=0)
        assert train_samples, "train 샘플 0개"
        mean, std = compute_feature_stats(train_samples)
        assert mean.shape == std.shape
        print(
            f"OK: 어휘 {len(vocab)}개, 샘플 {len(samples)}개"
            f"(train {len(train_samples)}/val {len(val_samples)}), feature_dim={mean.shape[0]}"
        )

        print("\n=== 3. collate_fn -> CTC forward/backward ===")
        ds = RecognizerDataset(train_samples, mean=mean, std=std)
        batch = collate_fn([ds[i] for i in range(len(ds))])
        model = SignCTCRecognizer(feature_dim=mean.shape[0], vocab_size=len(vocab), d_model=32, n_layers=1, n_heads=4)
        logits, out_lengths = model(batch["features"], batch["lengths"])
        loss = model.ctc_loss(logits, out_lengths, batch["targets"], batch["target_lengths"])
        assert torch.isfinite(loss), loss
        loss.backward()
        print(f"OK: CTC loss={loss.item():.4f} (배선 검증용, 수렴 의미 없음)")

    print("\n=== recognizer 학습 데이터 파이프라인 배선 확인 완료 ===")


if __name__ == "__main__":
    main()
