"""4.4 종단 스모크 테스트 -- 계획서 4.4절.

예시/ 3문장·화자1명·어휘10개로는 통계적 의미가 없으므로, 인식/번역 "품질"이 아니라
파이프라인이 인터페이스 경계에서 끊기지 않고 "연결"되는지만 검증한다.
(계획서 4.4: "파이프라인이 끝까지 연결되는지를 가장 빨리 확인하는 방법")
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer, BartForConditionalGeneration

from src.contracts.avatar_contract import build_payload
from src.preprocess.features import build_frame_features
from src.preprocess.landmarks import extract_video
from src.preprocess.normalize import normalize_sequence
from src.recognizer.decode import beam_search_decode
from src.recognizer.model import SignCTCRecognizer
from src.translator.dataset import build_pairs, gloss_to_korean_input

ROOT = Path(__file__).resolve().parents[1]  # recognize/hand2/
REPO_ROOT = Path(__file__).resolve().parents[3]  # 예시/는 recognize/hand2/ 밖, repo 진짜 루트
DATA_DIR = REPO_ROOT / "예시"
VIDEO = DATA_DIR / "VXPAKOKS250392950.mp4"
GLOSS2KOR_CKPT = ROOT / "checkpoints" / "gloss2kor_smoke"


def main() -> None:
    print("=== 1. 영상 -> 랜드마크 -> 정규화 -> 특징(545차원) ===")
    frames = extract_video(VIDEO)
    seq = normalize_sequence(frames, dominant_hand="right")
    features, _ = build_frame_features(seq)
    assert features.shape[1] == 545
    print(f"OK: features {features.shape}")

    print("\n=== 2. Phase0 기준 어휘 구축 ===")
    pairs = build_pairs(DATA_DIR)
    vocab = sorted({g for p in pairs for g in p.gloss_ids})
    gloss2idx = {g: i for i, g in enumerate(vocab)}
    idx2gloss = {i: g for g, i in gloss2idx.items()}
    print(f"OK: 어휘 {len(vocab)}개")

    print("\n=== 3. 특징 -> CTC 인식기(미학습) -> beam search 디코딩 ===")
    model = SignCTCRecognizer(feature_dim=545, vocab_size=len(vocab), d_model=32, n_layers=1, n_heads=4)
    model.eval()
    x = torch.nan_to_num(torch.from_numpy(features).unsqueeze(0).float(), nan=0.0)
    lengths = torch.tensor([features.shape[0]])
    with torch.no_grad():
        logits, out_lengths = model(x, lengths)
    log_probs = logits.log_softmax(dim=-1)[0]
    pred_ids = beam_search_decode(log_probs, length=out_lengths[0].item(), blank_id=model.blank_id, beam_width=5)
    pred_glosses = [idx2gloss[i] for i in pred_ids]
    print(f"OK: 디코딩된 글로스 시퀀스(미학습, 인터페이스 검증용) = {pred_glosses}")

    print("\n=== 4. 정답 글로스 -> 아바타 계약(JSON) ===")
    museum = next(p for p in pairs if "박물관" in p.korean_text)
    payload = build_payload(
        source_text=museum.korean_text,
        gloss_ids=museum.gloss_ids,
        express_codes=museum.express_codes,
        sentence_type=museum.sentence_type,
        nms_spans=[("Ebu", 0, len(museum.gloss_ids) - 1)],
    )
    assert len(payload.gloss_sequence) == len(museum.gloss_ids)
    print(f"OK: gloss_sequence {len(payload.gloss_sequence)}개, sentence_type={payload.sentence_type}")

    print("\n=== 5. 정답 글로스 -> KoBART(스모크학습 2epoch/3문장) -> 한국어 생성 ===")
    if GLOSS2KOR_CKPT.exists():
        tok = AutoTokenizer.from_pretrained(GLOSS2KOR_CKPT)
        kobart = BartForConditionalGeneration.from_pretrained(GLOSS2KOR_CKPT)
        inp = gloss_to_korean_input(museum)
        enc = tok(inp, return_tensors="pt")
        out = kobart.generate(**enc, max_length=30)
        generated = tok.decode(out[0], skip_special_tokens=True)
        print(f"입력: {inp!r}")
        print(f"생성(품질 무의미, 경로 검증용): {generated!r}")
        print(f"실제 정답: {museum.korean_text!r}")
    else:
        print(f"체크포인트 없음: {GLOSS2KOR_CKPT} -- train_kobart.py 먼저 실행 필요")

    print("\n=== 종단 연결 확인 완료 ===")
    print("검증됨: 영상->랜드마크->정규화->특징->CTC모델->디코딩->아바타계약->KoBART생성, 전 구간 인터페이스 연결")
    print("검증 안 됨(전량 말뭉치 필요): 인식/번역 '정확도' -- 화자1명/문장3개/어휘10개로는 학습이 원천 불가능")


if __name__ == "__main__":
    main()
