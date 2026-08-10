"""translator/dataset.py + contracts/avatar_contract.py 검증 (예시/ 3문장)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.contracts.avatar_contract import build_payload
from src.translator.dataset import build_pairs, gloss_to_korean_input, korean_to_gloss_target

DATA_DIR = Path(__file__).resolve().parents[1] / "예시"


def test_build_pairs_from_examples():
    pairs = build_pairs(DATA_DIR)
    assert len(pairs) == 3, f"예시 3문장이어야 하는데 {len(pairs)}개"

    museum = next(p for p in pairs if "박물관" in p.korean_text)
    assert museum.gloss_text == "박물관1 표1 아이1 나이:3살 후배1 공짜2", museum.gloss_text
    assert museum.korean_text == "박물관 입장권 3세 미만 유아는 무료인가요?", museum.korean_text
    assert museum.sentence_type == "question", "Ebu가 있는 문장은 question이어야 함"
    print(f"PASS: {len(pairs)}개 쌍 추출, 박물관 문장 검증 OK")
    for p in pairs:
        print(f"  [{p.sentence_type:9s}] {p.gloss_text}  ->  {p.korean_text}")


def test_gloss_to_korean_input_tags_question():
    pairs = build_pairs(DATA_DIR)
    museum = next(p for p in pairs if "박물관" in p.korean_text)
    inp = gloss_to_korean_input(museum)
    assert inp.startswith("[의문]"), inp
    assert "박물관1" in inp
    print(f"PASS: ②방향 입력 = {inp!r}")


def test_korean_to_gloss_target_has_no_nms_tag():
    pairs = build_pairs(DATA_DIR)
    museum = next(p for p in pairs if "박물관" in p.korean_text)
    tgt = korean_to_gloss_target(museum)
    assert tgt == museum.gloss_text
    assert "[의문]" not in tgt
    print(f"PASS: ④방향 타깃 = {tgt!r}")


def test_avatar_contract_roundtrip():
    pairs = build_pairs(DATA_DIR)
    museum = next(p for p in pairs if "박물관" in p.korean_text)
    payload = build_payload(
        source_text=museum.korean_text,
        gloss_ids=museum.gloss_ids,
        express_codes=museum.express_codes,
        sentence_type=museum.sentence_type,
        nms_spans=[("Ebu", 0, len(museum.gloss_ids) - 1)],
    )
    d = payload.to_dict()
    assert d["sentence_type"] == "question"
    assert len(d["gloss_sequence"]) == 6
    assert d["gloss_sequence"][3]["gloss_id"] == "나이:3살"
    assert d["gloss_sequence"][3]["express"] == "d"
    assert d["nms"][0]["type"] == "Ebu"
    print("PASS: avatar_contract JSON 스키마 정상 생성")
    import json
    print(json.dumps(d, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    test_build_pairs_from_examples()
    test_gloss_to_korean_input_tags_question()
    test_korean_to_gloss_target_has_no_nms_tag()
    test_avatar_contract_roundtrip()
    print("\n모든 테스트 통과")
