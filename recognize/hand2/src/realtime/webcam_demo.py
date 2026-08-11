"""웹캠 실시간 수어인식 데모 -- 계획서 2.5절(문장 단위 배치)의 간이 버전.

2.5절의 정식 문장종료감지("휴지 영역+N프레임")는 아직 없다. 대신 스페이스바를
누르면 그 시점까지 버퍼링된 프레임으로 인식을 실행하고 버퍼를 비운다 -- 수어를
한 문장 하고 스페이스바를 누르는 식으로 쓴다. q로 종료.

로컬(카메라 있는 이 컴퓨터)에서 실행한다. VM에서 학습한 체크포인트를 미리
받아와야 한다(vocab.json/feature_stats.npz/best.pt 또는 last.pt).

사용법:
    python -m src.realtime.webcam_demo --checkpoint checkpoints/recognizer_real \
        [--gloss2kor checkpoints/gloss2kor_real] [--camera 0] [--dominant-hand right]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from src.preprocess.features import build_frame_features
from src.preprocess.landmarks import TasksLandmarker
from src.preprocess.normalize import normalize_sequence
from src.recognizer.decode import beam_search_decode
from src.recognizer.model import SignCTCRecognizer


def load_recognizer(ckpt_dir: Path) -> tuple[SignCTCRecognizer, dict[int, str], np.ndarray, np.ndarray]:
    vocab: dict[str, int] = json.loads((ckpt_dir / "vocab.json").read_text(encoding="utf-8"))
    idx2gloss = {i: g for g, i in vocab.items()}

    stats = np.load(ckpt_dir / "feature_stats.npz")
    mean, std = stats["mean"], stats["std"]

    weights_path = ckpt_dir / "best.pt" if (ckpt_dir / "best.pt").exists() else ckpt_dir / "last.pt"
    model = SignCTCRecognizer(feature_dim=int(mean.shape[0]), vocab_size=len(vocab))
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model, idx2gloss, mean, std


def recognize(
    model: SignCTCRecognizer, idx2gloss: dict[int, str], mean: np.ndarray, std: np.ndarray, frames: list
) -> list[str]:
    if len(frames) < 4:  # CTC 다운샘플(4배) 미만이면 의미 있는 출력이 안 나옴
        return []
    seq = normalize_sequence(frames, dominant_hand="right")
    features, _ = build_frame_features(seq)
    features = np.nan_to_num(features.astype(np.float32), nan=0.0)
    features = (features - mean) / std

    x = torch.from_numpy(features).unsqueeze(0)
    lengths = torch.tensor([features.shape[0]])
    with torch.no_grad():
        logits, out_lengths = model(x, lengths)
    log_probs = logits.log_softmax(dim=-1)[0]
    ids = beam_search_decode(log_probs, length=int(out_lengths[0]), blank_id=model.blank_id, beam_width=5)
    return [idx2gloss.get(i, "?") for i in ids]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/recognizer_real"))
    ap.add_argument("--gloss2kor", type=Path, default=None, help="주면 인식된 글로스를 한국어로도 생성(gloss2kor 체크포인트 경로)")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    model, idx2gloss, mean, std = load_recognizer(args.checkpoint)
    print(f"인식기 로드됨: 어휘 {len(idx2gloss)}개 ({args.checkpoint})")

    kobart_tok = kobart_model = None
    if args.gloss2kor is not None:
        from transformers import AutoTokenizer, BartForConditionalGeneration

        kobart_tok = AutoTokenizer.from_pretrained(args.gloss2kor)
        kobart_model = BartForConditionalGeneration.from_pretrained(args.gloss2kor)
        print(f"KoBART(글로스->한국어) 로드됨: {args.gloss2kor}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise IOError(f"카메라를 열 수 없음: index={args.camera}")

    buffer: list = []
    last_result = "스페이스바를 눌러 인식 실행"
    print("스페이스바: 인식 실행 / q: 종료")

    with TasksLandmarker(fps=30.0) as landmarker:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                buffer.append(landmarker.process_frame(frame))

                disp = frame.copy()
                cv2.putText(disp, f"buffer: {len(buffer)}f", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(disp, last_result, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("hand2 sign recognition demo", disp)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    glosses = recognize(model, idx2gloss, mean, std, buffer)
                    gloss_text = " ".join(glosses) if glosses else "(인식 안 됨)"
                    print(f"gloss: {gloss_text}")
                    last_result = f"gloss: {gloss_text}"

                    if kobart_model is not None and glosses:
                        enc = kobart_tok(gloss_text, return_tensors="pt")
                        out = kobart_model.generate(
                            **enc, max_length=64, no_repeat_ngram_size=3, repetition_penalty=1.3, num_beams=4
                        )
                        kor = kobart_tok.decode(out[0], skip_special_tokens=True)
                        print(f"한국어: {kor}")
                        last_result += f" | {kor}"
                    buffer = []
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
