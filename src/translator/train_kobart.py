"""KoBART 파인튜닝 -- 계획서 2.4절. ②(글로스→한국어)/④(한국어→글로스) 양방향 공용.

D-4 확정: 병렬 문장쌍 119,495개(실측) 기준 전체 파인튜닝, max_length 64~128.
KoBART는 공개 체크포인트가 사실상 base급(gogamza/kobart-base-v2) 하나뿐이라
"모델 크기 선택"이라는 결정 자체가 없다(계획서 2.4).

지금 이 저장소엔 예시/ 3문장만 있어 실제 학습(수렴)은 안 되지만, 코드 경로
(토크나이즈/순전파/역전파/체크포인트 저장)는 이 3문장으로 검증한다.
전량 말뭉치가 오면 --data-dir만 바꿔서 그대로 재사용한다.

사용법:
    python train_kobart.py --data-dir ../../예시 --direction gloss2kor \
        --out-dir ../../checkpoints/gloss2kor --epochs 1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    BartForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

from src.translator.dataset import (
    TranslationPair,
    build_pairs,
    gloss_to_korean_input,
    korean_to_gloss_target,
)

CHECKPOINT = "gogamza/kobart-base-v2"
MAX_LENGTH = 128  # 계획서 2.4: 평균 7.57어절/문장, 512는 과함


class Seq2SeqPairDataset(Dataset):
    """direction에 따라 입출력 방향만 바꾸는 공용 데이터셋. 계획서: "같은 병렬 데이터를
    방향만 바꿔 두 모델로 학습"."""

    def __init__(self, pairs: list[TranslationPair], direction: str, tokenizer, max_length: int = MAX_LENGTH):
        if direction == "gloss2kor":
            self.inputs = [gloss_to_korean_input(p) for p in pairs]
            self.targets = [p.korean_text for p in pairs]
        elif direction == "kor2gloss":
            self.inputs = [p.korean_text for p in pairs]
            self.targets = [korean_to_gloss_target(p) for p in pairs]
        else:
            raise ValueError(f"알 수 없는 direction: {direction}")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> dict:
        model_inputs = self.tokenizer(
            self.inputs[idx], max_length=self.max_length, truncation=True, padding="max_length", return_tensors="pt"
        )
        labels = self.tokenizer(
            text_target=self.targets[idx],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100  # loss에서 패딩 무시
        return {
            "input_ids": model_inputs["input_ids"].squeeze(0),
            "attention_mask": model_inputs["attention_mask"].squeeze(0),
            "labels": labels,
        }


def train(data_dir: Path, direction: str, out_dir: Path, epochs: int, batch_size: int = 4) -> None:
    pairs = build_pairs(data_dir)
    if not pairs:
        raise ValueError(f"{data_dir}에서 유효한 문장쌍을 찾지 못함")
    print(f"[{direction}] 학습쌍 {len(pairs)}개 로드")

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = BartForConditionalGeneration.from_pretrained(CHECKPOINT)
    dataset = Seq2SeqPairDataset(pairs, direction=direction, tokenizer=tokenizer)

    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=min(batch_size, len(dataset)),
        learning_rate=3e-5,
        logging_steps=1,
        save_strategy="epoch",
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset)
    trainer.train()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"저장됨: {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--direction", choices=["gloss2kor", "kor2gloss"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    train(args.data_dir, args.direction, args.out_dir, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
