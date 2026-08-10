"""CTC 인식기 학습 -- 계획서 2.0/2.1/2.3/4.1절.

절차:
  1. data_dir 전체에서 어휘(vocab) 구축 (D-3: 하드코딩 안 함)
  2. 랜드마크 캐시(Phase 0.5)가 이미 있는 (문장, 뷰)만 샘플로 수집 -- 전량 추출을
     기다리지 않고 그 시점까지 캐시된 것만으로 바로 학습 시작
  3. sentence_id 단위 train/val 분할 (L/R/중앙 뷰는 항상 같은 split -- 4.1절)
  4. train split 특징으로 z-score 통계 산출, val에도 그대로 적용 (2.1-5: 누출 방지)
  5. WER(편집거리 기반, 4.1절)로 매 epoch 검증

사용법:
    python -m src.recognizer.train --data-dir data/corpus_2025 \
        --landmarks-dir data/landmarks --out-dir checkpoints/recognizer --epochs 10
"""
from __future__ import annotations

import argparse
from pathlib import Path

import jiwer
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.recognizer.dataset import (
    RecognizerDataset,
    build_samples,
    build_vocab,
    collate_fn,
    compute_feature_stats,
    save_vocab,
    split_by_sentence,
)
from src.recognizer.decode import beam_search_decode, greedy_decode
from src.recognizer.model import SignCTCRecognizer


def evaluate(model: SignCTCRecognizer, loader: DataLoader, device: str, decode: str = "greedy") -> float:
    model.eval()
    refs: list[str] = []
    hyps: list[str] = []
    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            lengths = batch["lengths"].to(device)
            targets = batch["targets"]
            target_lengths = batch["target_lengths"]

            logits, out_lengths = model(features, lengths)
            log_probs = logits.log_softmax(dim=-1)

            offset = 0
            for i in range(features.shape[0]):
                t_len = int(target_lengths[i])
                ref = targets[offset : offset + t_len].tolist()
                offset += t_len
                lp = log_probs[i].cpu()
                length_i = int(out_lengths[i])
                if decode == "beam":
                    hyp = beam_search_decode(lp, length_i, blank_id=model.blank_id)
                else:
                    hyp = greedy_decode(lp, length_i, blank_id=model.blank_id)
                refs.append(" ".join(map(str, ref)))
                hyps.append(" ".join(map(str, hyp)))
    return jiwer.wer(refs, hyps)


def train(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = build_vocab(args.data_dir)
    if not vocab:
        raise ValueError(f"{args.data_dir}에서 유효 글로스를 찾지 못함")
    save_vocab(vocab, out_dir / "vocab.json")
    print(f"어휘 {len(vocab)}개")

    samples = build_samples(args.data_dir, args.landmarks_dir, vocab)
    if not samples:
        raise ValueError(f"{args.landmarks_dir}에 캐시된 랜드마크가 없음 -- Phase 0.5(phase0_5_stream.py) 먼저 실행할 것")
    print(f"학습 가능 샘플 {len(samples)}개 (랜드마크 캐시 존재하는 것만)")

    train_samples, val_samples = split_by_sentence(samples, val_ratio=args.val_ratio, seed=args.seed)
    print(f"train {len(train_samples)} / val {len(val_samples)}")

    mean, std = compute_feature_stats(train_samples)
    np.savez(out_dir / "feature_stats.npz", mean=mean, std=std)
    feature_dim = mean.shape[0]

    train_ds = RecognizerDataset(train_samples, mean=mean, std=std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    val_loader = None
    if val_samples:
        val_ds = RecognizerDataset(val_samples, mean=mean, std=std)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SignCTCRecognizer(
        feature_dim=feature_dim,
        vocab_size=len(vocab),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    ).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_wer = float("inf")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            features = batch["features"].to(device)
            lengths = batch["lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)

            logits, out_lengths = model(features, lengths)
            loss = model.ctc_loss(logits, out_lengths, targets, target_lengths)

            optim.zero_grad()
            loss.backward()
            optim.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(len(train_loader), 1)
        msg = f"[epoch {epoch + 1}/{args.epochs}] train_loss={avg_loss:.4f}"

        if val_loader is not None:
            wer = evaluate(model, val_loader, device)
            msg += f" val_WER={wer:.4f}"
            if wer < best_wer:
                best_wer = wer
                torch.save(model.state_dict(), out_dir / "best.pt")
        print(msg, flush=True)
        torch.save(model.state_dict(), out_dir / "last.pt")

    print(f"저장됨: {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--landmarks-dir", type=Path, default=Path("data/landmarks"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=8)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
