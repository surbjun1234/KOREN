"""KoBART 학습용 (글로스 텍스트 <-> 한국어 문장) 쌍 추출. 계획서 2.4절.

같은 JSON 어노테이션에서 방향만 바꿔 두 데이터셋을 만든다:
  ② 글로스->한국어: input=gloss_text(NMS 태그 포함), target=koreanText
  ④ 한국어->글로스: input=koreanText, target=gloss_text(NMS 없이 글로스만
     -- nms는 아바타 계약(contracts/avatar_contract.py)에서 별도 필드로 붙는다)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.preprocess.phase0_stats import load_sentence


@dataclass
class TranslationPair:
    sentence_id: str
    gloss_text: str      # "박물관1 표1 아이1 나이:3살 후배1 공짜2"
    korean_text: str     # "박물관 입장권 3세 미만 유아는 무료인가요?"
    sentence_type: str   # "question" | "statement"
    gloss_ids: list[str]
    express_codes: list[str]


def _sentence_type(nms_script: dict | None) -> str:
    """Ebu(눈썹올림) 존재 여부로 의문문 판별 -- 계획서 2.3절 근거."""
    ebu = (nms_script or {}).get("Ebu")
    return "question" if ebu else "statement"


def build_pairs(data_dir: Path) -> list[TranslationPair]:
    """data_dir 아래 모든 JSON을 재귀 스캔해 학습쌍을 만든다.

    phase0_stats.load_sentence의 결함 필터링(참고 논문 Fig.3 준용)을 그대로 재사용한다.
    """
    pairs: list[TranslationPair] = []
    for json_path in sorted(data_dir.rglob("*.json")):
        data = load_sentence(json_path)
        if data is None:
            continue
        korean_text = ((data.get("krlgg_sntenc") or {}).get("koreanText") or "").strip()
        if not korean_text:
            continue

        gestures = sorted(data["_valid_strong"], key=lambda g: float(g["start"]))
        gloss_ids = [str(g["gloss_id"]) for g in gestures]
        express_codes = [str(g.get("express") or "s") for g in gestures]

        pairs.append(
            TranslationPair(
                sentence_id=data.get("id") or json_path.stem,
                gloss_text=" ".join(gloss_ids),
                korean_text=korean_text,
                sentence_type=_sentence_type(data.get("nms_script")),
                gloss_ids=gloss_ids,
                express_codes=express_codes,
            )
        )
    return pairs


TAG_BY_TYPE = {"question": "[의문]", "statement": "", "negation": "[부정]"}


def gloss_to_korean_input(pair: TranslationPair) -> str:
    """② 방향 입력 문자열: NMS 태그 + 글로스 시퀀스."""
    tag = TAG_BY_TYPE.get(pair.sentence_type, "")
    text = f"{tag} {pair.gloss_text}".strip()
    return text


def korean_to_gloss_target(pair: TranslationPair) -> str:
    """④ 방향 타깃 문자열: 글로스 시퀀스만."""
    return pair.gloss_text
