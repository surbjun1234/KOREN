"""CTC 디코딩 -- greedy + beam search(폭5 기본). 계획서 2.3절.

beam search를 기본으로 채택한 이유(계획서 2.3): 문장 단위 배치 구조(2.5절)라
프레임 단위 지연 제약이 없어 beam search의 추가 지연을 감당할 수 있고, 애매한
프레임의 오류를 문맥으로 정정할 수 있다.
"""
from __future__ import annotations

import math

import torch

NEG_INF = float("-inf")


def greedy_decode(log_probs: torch.Tensor, length: int, blank_id: int) -> list[int]:
    """log_probs: (T, V+1) 로그확률, 길이 length까지만 사용 -> collapse된 라벨 시퀀스."""
    ids = log_probs[:length].argmax(dim=-1).tolist()
    out: list[int] = []
    prev: int | None = None
    for i in ids:
        if i != blank_id and i != prev:
            out.append(i)
        prev = i
    return out


def _logaddexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def beam_search_decode(
    log_probs: torch.Tensor,
    length: int,
    blank_id: int,
    beam_width: int = 5,
    frame_topk: int = 20,
) -> list[int]:
    """CTC prefix beam search(Hannun 스타일). 한 시퀀스씩 처리한다(배치 루프는 호출측).

    frame_topk: 매 시점 전체 어휘를 다 펼치면 어휘가 클 때(수천) 느려지므로,
    프레임당 확률 상위 frame_topk개 심볼만 확장 후보로 본다. beam_width보다
    충분히 크게 잡으면 beam search 결과에 실질적 영향이 거의 없다.

    beams: {prefix(tuple[int,...]): (log p_blank로 끝남, log p_비blank로 끝남)}
    """
    log_probs = log_probs[:length]
    T, V = log_probs.shape
    topk = min(frame_topk, V)

    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}

    for t in range(T):
        frame = log_probs[t]
        top_vals, top_idx = torch.topk(frame, topk)
        candidates = list(zip(top_idx.tolist(), top_vals.tolist()))
        blank_logp = frame[blank_id].item()

        next_beams: dict[tuple[int, ...], tuple[float, float]] = {}

        def upd(prefix: tuple[int, ...], d_blank: float = NEG_INF, d_nonblank: float = NEG_INF) -> None:
            nb, nnb = next_beams.get(prefix, (NEG_INF, NEG_INF))
            next_beams[prefix] = (_logaddexp(nb, d_blank), _logaddexp(nnb, d_nonblank))

        for prefix, (p_b, p_nb) in beams.items():
            p_total = _logaddexp(p_b, p_nb)

            # blank로 확장 -- 프리픽스는 그대로, p_blank만 누적
            upd(prefix, d_blank=p_total + blank_logp)

            for c, c_logp in candidates:
                if c == blank_id:
                    continue
                if prefix and prefix[-1] == c:
                    # 직전과 같은 심볼: blank 없이 이어지면 병합(반복 억제, non-blank 갱신)
                    upd(prefix, d_nonblank=p_nb + c_logp)
                    # blank를 거친 뒤 같은 심볼이 다시 나오면 별개 글자로 인정
                    upd(prefix + (c,), d_nonblank=p_b + c_logp)
                else:
                    upd(prefix + (c,), d_nonblank=p_total + c_logp)

        ranked = sorted(next_beams.items(), key=lambda kv: _logaddexp(*kv[1]), reverse=True)
        beams = dict(ranked[:beam_width])

    best_prefix = max(beams.items(), key=lambda kv: _logaddexp(*kv[1]))[0]
    return list(best_prefix)
