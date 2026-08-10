"""Phase 0 -- 데이터 실측 집계 스크립트.

계획 문서(1절) 대응:
  1. 총 문장 수 / 고유 gloss_id 수
  2. gloss_id별 출현 빈도 분포
  3. potogrf.sl_speaker_id distinct 개수
  4. express 코드 비율 (s/f/d/n)
  5. nms_script 항목별 출현률
  6. 랜드마크 유실률은 이 스크립트의 범위 밖 (extract.py가 실제 추출 후 별도 산출)

결함 데이터 필터링(참고 논문 Fig.3 알고리즘 준용)을 집계 전에 적용한다:
  - sign_script.sign_gestures_strong 가 없거나 빈 리스트
  - 개별 gesture의 start/end 가 없거나 비정상(start > end, 음수 등)
  - gloss_id 가 없거나 공백
지금은 예시/ 3문장으로 검증하지만, 데이터 폴더 경로만 바꾸면 전량 말뭉치(119,495문장)에도
그대로 쓸 수 있도록 폴더를 재귀 스캔한다 -- 특정 파일명을 하드코딩하지 않는다.

사용법:
    python phase0_stats.py --data-dir ../../예시 --out ../../data/stats/corpus_summary.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


NMS_KEYS = ["Mmo", "Hno", "Mo1", "Hs", "EBf", "Mctr", "Ci", "Ebu"]


def is_valid_gesture(g: dict[str, Any]) -> bool:
    """참고 논문 Fig.3 필터링 기준을 글로스 하나에 적용."""
    gloss_id = g.get("gloss_id")
    if not gloss_id or not str(gloss_id).strip():
        return False
    start, end = g.get("start"), g.get("end")
    if start is None or end is None:
        return False
    try:
        start, end = float(start), float(end)
    except (TypeError, ValueError):
        return False
    if start < 0 or end < 0 or start > end:
        return False
    return True


def load_sentence(json_path: Path) -> dict[str, Any] | None:
    """JSON 하나를 읽고 결함이면 None, 정상이면 파싱된 dict 반환."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None

    sign_script = data.get("sign_script")
    if not isinstance(sign_script, dict):
        return None
    strong = sign_script.get("sign_gestures_strong")
    if not isinstance(strong, list) or len(strong) == 0:
        return None

    valid_strong = [g for g in strong if is_valid_gesture(g)]
    if not valid_strong:
        return None

    data = dict(data)
    data["_valid_strong"] = valid_strong
    return data


def collect_stats(data_dir: Path) -> dict[str, Any]:
    json_paths = sorted(data_dir.rglob("*.json"))

    total_files = len(json_paths)
    sentences: list[dict[str, Any]] = []
    excluded = 0

    for p in json_paths:
        parsed = load_sentence(p)
        if parsed is None:
            excluded += 1
            continue
        sentences.append(parsed)

    gloss_counter: Counter[str] = Counter()
    express_counter: Counter[str] = Counter()
    speaker_ids: set[str] = set()
    nms_sentence_hits: Counter[str] = Counter()

    for s in sentences:
        for g in s["_valid_strong"]:
            gloss_counter[str(g["gloss_id"])] += 1
            express = g.get("express") or "(빈값)"
            express_counter[express] += 1

        speaker_id = (s.get("potogrf") or {}).get("sl_speaker_id")
        if speaker_id:
            speaker_ids.add(str(speaker_id))

        nms_script = s.get("nms_script") or {}
        for key in NMS_KEYS:
            val = nms_script.get(key)
            if val:  # null 또는 빈 리스트가 아니면 이 문장에 해당 비수지가 등장
                nms_sentence_hits[key] += 1

    n_sentences = len(sentences)
    vocab_size = len(gloss_counter)
    freq_values = sorted(gloss_counter.values())
    long_tail = sum(1 for v in freq_values if v <= 2)

    express_total = sum(express_counter.values()) or 1
    express_ratio = {k: round(v / express_total, 4) for k, v in express_counter.items()}

    nms_ratio = {
        k: round(nms_sentence_hits.get(k, 0) / n_sentences, 4) if n_sentences else 0.0
        for k in NMS_KEYS
    }

    return {
        "data_dir": str(data_dir),
        "files_found": total_files,
        "sentences_valid": n_sentences,
        "sentences_excluded_by_filter": excluded,
        "gloss_vocab_size": vocab_size,
        "gloss_freq_long_tail_le2": long_tail,
        "gloss_freq_long_tail_ratio": round(long_tail / vocab_size, 4) if vocab_size else 0.0,
        "gloss_top20": gloss_counter.most_common(20),
        "speaker_distinct_count": len(speaker_ids),
        "speaker_ids": sorted(speaker_ids),
        "express_ratio": express_ratio,
        "nms_sentence_occurrence_ratio": nms_ratio,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True, help="JSON 어노테이션이 있는 루트 폴더 (재귀 탐색)")
    ap.add_argument("--out", type=Path, default=None, help="결과 JSON 저장 경로")
    args = ap.parse_args()

    stats = collect_stats(args.data_dir)

    text = json.dumps(stats, ensure_ascii=False, indent=2)
    print(text)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"\n-> saved to {args.out}")


if __name__ == "__main__":
    main()
