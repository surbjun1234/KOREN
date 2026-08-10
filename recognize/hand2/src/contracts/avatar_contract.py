"""④(한국어→글로스) -> ⑤(3D 아바타, 팀원 담당) 인터페이스 계약. 계획서 2.4절.

express/nms를 지금부터 포함하는 이유: 아바타가 지문자(f)와 수지(s)를 다르게
렌더링해야 하고, 눈썹·고개 정보 없이는 의문문 표현이 불가능하기 때문이다.
나중에 스키마를 바꾸면 팀원 작업이 깨진다 -- 이 스키마가 곧 계약이다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

SentenceType = Literal["statement", "question", "negation"]


@dataclass
class GlossToken:
    order: int
    gloss_id: str
    express: str  # "s"=수지 "f"=지화 "d"=동적숫자 "n"=숫자
    dominant: bool = True  # strong(우세손) 기준 시퀀스이므로 기본 True


@dataclass
class NmsSpan:
    type: str  # nms_script의 8종 키 (Mmo/Hno/Mo1/Hs/EBf/Mctr/Ci/Ebu) 중 하나
    start_order: int  # 이 비수지가 걸리는 gloss_sequence의 시작 order
    end_order: int


@dataclass
class AvatarPayload:
    source_text: str
    sentence_type: SentenceType
    gloss_sequence: list[GlossToken] = field(default_factory=list)
    nms: list[NmsSpan] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def build_payload(
    source_text: str,
    gloss_ids: list[str],
    express_codes: list[str],
    sentence_type: SentenceType = "statement",
    nms_spans: list[tuple[str, int, int]] | None = None,
) -> AvatarPayload:
    """④(KoBART 한국어→글로스) 추론 결과를 계약 스키마로 변환."""
    if len(gloss_ids) != len(express_codes):
        raise ValueError("gloss_ids와 express_codes 길이가 다름")
    tokens = [
        GlossToken(order=i, gloss_id=g, express=e, dominant=True)
        for i, (g, e) in enumerate(zip(gloss_ids, express_codes))
    ]
    nms = [NmsSpan(type=t, start_order=s, end_order=e) for (t, s, e) in (nms_spans or [])]
    return AvatarPayload(source_text=source_text, sentence_type=sentence_type, gloss_sequence=tokens, nms=nms)
