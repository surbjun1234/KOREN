"""CTC 인식기(model.py) + 디코딩(decode.py) 검증. 합성 데이터, 실제 학습 불필요."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.recognizer.decode import beam_search_decode, greedy_decode
from src.recognizer.model import SignCTCRecognizer, conv1d_out_len, make_padding_mask


def test_conv_out_len_matches_actual():
    # 실제 conv1d 출력 길이와 공식이 일치하는지 확인 (패딩된 배치의 실길이 추적용)
    for in_len in [17, 32, 90, 164]:
        x = torch.randn(1, 8, in_len)
        conv = torch.nn.Conv1d(8, 16, kernel_size=5, stride=2, padding=2)
        actual = conv(x).shape[-1]
        formula = conv1d_out_len(torch.tensor([in_len]), kernel=5, stride=2, padding=2).item()
        assert actual == formula, f"in_len={in_len}: actual={actual}, formula={formula}"
    print("PASS: conv1d_out_len formula matches actual output length")


def test_padding_mask():
    lengths = torch.tensor([3, 5, 2])
    mask = make_padding_mask(lengths, max_len=5)
    expected = torch.tensor([
        [False, False, False, True, True],
        [False, False, False, False, False],
        [False, False, True, True, True],
    ])
    assert torch.equal(mask, expected), mask
    print("PASS: padding mask correct")


def test_forward_shape_and_length_tracking():
    torch.manual_seed(0)
    feature_dim, vocab_size = 545, 37  # 어휘수는 임의값 -- D-3: 하드코딩 안 함을 확인
    model = SignCTCRecognizer(feature_dim=feature_dim, vocab_size=vocab_size, d_model=32, n_layers=1, n_heads=4)

    B, T = 3, 90
    x = torch.randn(B, T, feature_dim)
    lengths = torch.tensor([90, 60, 30])

    logits, out_lengths = model(x, lengths)
    assert logits.shape == (B, out_lengths.max().item(), vocab_size + 1), logits.shape
    # 짧은 시퀀스의 다운샘플 후 길이가 더 짧아야 함(순서 보존)
    assert out_lengths[0] >= out_lengths[1] >= out_lengths[2]
    print(f"PASS: forward shape {logits.shape}, out_lengths={out_lengths.tolist()}")


def test_ctc_loss_backward():
    torch.manual_seed(0)
    feature_dim, vocab_size = 545, 10
    model = SignCTCRecognizer(feature_dim=feature_dim, vocab_size=vocab_size, d_model=32, n_layers=1, n_heads=4)

    B, T = 2, 60
    x = torch.randn(B, T, feature_dim)
    lengths = torch.tensor([60, 60])
    logits, out_lengths = model(x, lengths)

    targets = torch.tensor([1, 2, 3, 4, 5, 6])  # 배치 두 샘플 합쳐 6개 라벨
    target_lengths = torch.tensor([3, 3])

    loss = model.ctc_loss(logits, out_lengths, targets, target_lengths)
    assert torch.isfinite(loss), f"loss가 유한하지 않음: {loss}"
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0, "역전파 후 그래디언트가 전부 0"
    print(f"PASS: CTC loss={loss.item():.4f}, grad_norm={grad_norm:.4f}")


def test_greedy_decode_collapses_repeats_and_blanks():
    # [blank, A, A, blank, B, B, B, blank] -> [A, B]
    vocab_size = 3  # A=0,B=1,C=2, blank=3
    blank = vocab_size
    seq = [blank, 0, 0, blank, 1, 1, 1, blank]
    log_probs = torch.full((len(seq), vocab_size + 1), -10.0)
    for t, i in enumerate(seq):
        log_probs[t, i] = 0.0  # 사실상 100% 확신
    out = greedy_decode(log_probs, length=len(seq), blank_id=blank)
    assert out == [0, 1], out
    print("PASS: greedy_decode collapses repeats/blanks correctly")


def test_greedy_decode_distinguishes_blank_separated_repeats():
    # [A, blank, A] -> [A, A] (blank로 분리된 반복은 별개 글자)
    vocab_size = 2
    blank = vocab_size
    seq = [0, blank, 0]
    log_probs = torch.full((len(seq), vocab_size + 1), -10.0)
    for t, i in enumerate(seq):
        log_probs[t, i] = 0.0
    out = greedy_decode(log_probs, length=len(seq), blank_id=blank)
    assert out == [0, 0], out
    print("PASS: greedy_decode keeps blank-separated repeats distinct")


def test_beam_search_matches_greedy_on_confident_sequence():
    # 확신도가 매우 높은(거의 one-hot) 시퀀스에서는 beam search도 greedy와 같은 답을 내야 함
    vocab_size = 5
    blank = vocab_size
    seq = [blank, 2, 2, blank, 4, blank, 1, 1, 1, blank]
    log_probs = torch.full((len(seq), vocab_size + 1), -20.0)
    for t, i in enumerate(seq):
        log_probs[t, i] = 0.0
    greedy = greedy_decode(log_probs, length=len(seq), blank_id=blank)
    beam = beam_search_decode(log_probs, length=len(seq), blank_id=blank, beam_width=5)
    assert greedy == beam == [2, 4, 1], f"greedy={greedy}, beam={beam}"
    print(f"PASS: beam search matches greedy on confident input: {beam}")


def test_beam_search_recovers_from_ambiguous_frame():
    # 한 프레임만 애매(두 후보가 비슷한 확률)하고 나머지는 확신 -- beam이 여러 경로를
    # 유지하다가 문맥(나머지 프레임들)으로 정답을 골라내는지 확인
    vocab_size = 3  # A=0, B=1, C=2, blank=3
    blank = vocab_size
    T = 5
    log_probs = torch.full((T, vocab_size + 1), -20.0)
    log_probs[0, 0] = 0.0       # A 확실
    log_probs[1, blank] = 0.0   # blank 확실
    log_probs[2, 1] = -0.1      # B가 근소 우세
    log_probs[2, 2] = -0.15     # C가 근소 열세 (애매한 프레임)
    log_probs[3, blank] = 0.0   # blank 확실
    log_probs[4, 1] = 0.0       # B 확실 (문맥상 2번 프레임도 B였을 확률이 높아짐)

    beam = beam_search_decode(log_probs, length=T, blank_id=blank, beam_width=5)
    assert beam == [0, 1, 1], f"beam={beam} (기대: [A,B,B] -- 문맥으로 B가 우세해야 함)"
    print(f"PASS: beam search uses context to resolve ambiguous frame: {beam}")


if __name__ == "__main__":
    test_conv_out_len_matches_actual()
    test_padding_mask()
    test_forward_shape_and_length_tracking()
    test_ctc_loss_backward()
    test_greedy_decode_collapses_repeats_and_blanks()
    test_greedy_decode_distinguishes_blank_separated_repeats()
    test_beam_search_matches_greedy_on_confident_sequence()
    test_beam_search_recovers_from_ambiguous_frame()
    print("\n모든 테스트 통과")
