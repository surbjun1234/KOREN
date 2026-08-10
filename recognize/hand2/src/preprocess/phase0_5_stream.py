"""Phase 0.5 -- 스트리밍 랜드마크 추출. 계획서 1절 D-7b.

데이터 975GB > VM 디스크 300GB라 "전량 다운로드 후 추출"이 불가능하다. 대신
"묶음(batch) 단위로 받기 -> 추출 -> 원본 영상 삭제 -> 다음 묶음"을 반복한다.

D-8/D-10 해소됨: 배급 방식은 세분화 API가 아니라 GUI(Horizon)+INNORIX Agent로 도메인
단위 zip을 통째로 받는 방식으로 확정. download_batch()는 더 이상 안 쓴다(참고용으로만
남김) -- 실사용은 --local-dir로 이미 받아 압축 해제된 폴더를 직접 처리한다. 처리 루프
(추출->캐싱->삭제)는 그대로 재사용된다.

L/R/중앙 3각도(2.0/Q11 결정: "L/R 멀티뷰를 별도 샘플로 사용")를 각각 독립 캐시로 저장한다.

테스트(API 없이 제어흐름 검증):
    python -m src.preprocess.phase0_5_stream --mock-dir 예시 \
        --landmarks-dir data/landmarks --staging-dir data/_staging
"""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.preprocess.features import build_frame_features
from src.preprocess.landmarks import TasksLandmarker, extract_video
from src.preprocess.normalize import normalize_sequence
from src.preprocess.phase0_stats import load_sentence

# 계획서 D-7b: 병원/공공기관 도메인 우선순위. 실제 태그 체계는 데이터를 받아봐야
# 확정된다 -- 지금은 예시/에서 관찰된 필드(realm/thema/category)에 대한 느슨한
# 키워드 매칭으로 시작하고, 실데이터가 오면 정확한 값으로 교체한다.
PRIORITY_KEYWORDS = ["병원", "의료", "공공", "행정", "민원", "관공서", "복지"]

VIEW_SUFFIXES = ["", "_L", "_R"]  # 중앙/좌/우


class DownloadNotConfigured(RuntimeError):
    """API 키·엔드포인트가 아직 확정되지 않았음을 알리는 표시 예외."""


def download_batch(criteria: dict, dest_dir: Path) -> list[Path]:
    """말뭉치 API에서 criteria에 맞는 문장 묶음을 dest_dir에 내려받고 JSON 경로 목록을 반환.

    TODO(D-8/D-10 해소 후 구현): kli.korean.go.kr/restapi/v1/corpus/download?keyVal=...
    현재는 API 승인 대기 중이라 실제 다운로드 로직이 없다. 승인 나면:
      1. keyVal로 다운로드 페이지 URL을 받는다
      2. 그 페이지에서 실제 파일(들)을 dest_dir로 저장
      3. dest_dir 안의 *.json 경로 리스트를 반환하도록 채운다
    """
    raise DownloadNotConfigured(
        "API 키 미발급(승인 대기중, 계획서 D-9). 테스트는 --mock-dir로 로컬 예시 데이터를 사용할 것."
    )


def local_json_paths(source_dir: Path) -> list[Path]:
    """실제 배급 방식(D-7b 재확인): API 스트리밍이 아니라 수동 GUI+INNORIX Agent로
    도메인 단위 zip을 통째로 받아 압축 해제하는 방식으로 확정됐다. 이미 로컬에 있는
    JSON+영상을 그대로 처리 대상으로 삼는다 -- staging 복사(다운로드 흉내) 불필요."""
    return sorted(source_dir.rglob("*.json"))


def mock_download_batch(source_dir: Path, dest_dir: Path) -> list[Path]:
    """API 대신 로컬 폴더를 '이미 받아온 묶음'처럼 취급 (제어흐름 검증용)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for json_path in sorted(source_dir.glob("*.json")):
        dest_json = dest_dir / json_path.name
        shutil.copy2(json_path, dest_json)
        stem = json_path.stem
        for view in VIEW_SUFFIXES:
            src_video = source_dir / f"{stem}{view}.mp4"
            if src_video.exists():
                shutil.copy2(src_video, dest_dir / src_video.name)
        copied.append(dest_json)
    return copied


def priority_score(json_path: Path) -> int:
    """숫자가 작을수록 먼저 처리(우선순위 높음). 병원/공공기관 도메인 매칭 시 0, 아니면 1."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return 2
    krlgg = data.get("krlgg_sntenc") or {}
    text = " ".join(str(krlgg.get(k, "")) for k in ("realm", "thema", "detailThema", "category"))
    return 0 if any(kw in text for kw in PRIORITY_KEYWORDS) else 1


@dataclass
class ExtractResult:
    key: str  # f"{sentence_id}_{view}"
    ok: bool
    reason: str = ""


def _extract_one_view(
    video_path: Path, landmarks_dir: Path, key: str, dominant_hand: str, landmarker: TasksLandmarker
) -> ExtractResult:
    out_path = landmarks_dir / f"{key}.npz"
    if out_path.exists():
        video_path.unlink(missing_ok=True)  # 이미 처리됨 -- 원본만 정리(재시작 대비)
        return ExtractResult(key, ok=True, reason="이미 캐시됨, 원본만 정리")

    frames = extract_video(video_path, landmarker=landmarker)
    seq = normalize_sequence(frames, dominant_hand=dominant_hand)
    features, layout = build_frame_features(seq)

    landmarks_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        features=features.astype(np.float32),
        layout_names=np.array(list(layout.keys())),
        layout_bounds=np.array(list(layout.values())),
    )
    video_path.unlink(missing_ok=True)  # 계획서 D-7b: 캐싱 성공 즉시 원본 삭제, 디스크 절약
    return ExtractResult(key, ok=True)


def process_and_delete(json_path: Path, landmarks_dir: Path, landmarker: TasksLandmarker) -> list[ExtractResult]:
    """JSON 하나(문장 1개) 처리: 중앙/L/R 각 영상마다 랜드마크 추출 -> npz 캐싱 -> 원본 삭제.

    L/R은 별도 샘플로 취급한다(계획서 2.0/Q11: L/R 멀티뷰를 증강으로 활용).
    """
    data = load_sentence(json_path)
    if data is None:
        return [ExtractResult(json_path.stem, ok=False, reason="결함 데이터(필터링됨)")]

    sentence_id = data.get("id") or json_path.stem
    speaker_hand = (data.get("potogrf") or {}).get("sl_speaker_hand") or "right_handed"
    dominant = "left" if "left" in speaker_hand else "right"

    results: list[ExtractResult] = []
    stem = json_path.stem
    for view in VIEW_SUFFIXES:
        video_path = json_path.parent / f"{stem}{view}.mp4"
        key = f"{sentence_id}{view}"
        if not video_path.exists():
            if view == "":  # 중앙 영상이 없으면 이 문장은 결측으로 기록
                results.append(ExtractResult(key, ok=False, reason="중앙 영상 없음"))
            continue
        try:
            results.append(_extract_one_view(video_path, landmarks_dir, key, dominant, landmarker))
        except Exception as exc:  # noqa: BLE001 -- 배치 작업 중 한 파일 실패로 전체가 죽으면 안 됨
            results.append(ExtractResult(key, ok=False, reason=f"추출 실패: {exc}"))
    return results


def run(batch_json_paths: list[Path], landmarks_dir: Path, manifest_path: Path) -> None:
    """묶음 하나(JSON 경로 목록)를 우선순위대로 처리하고 진행 상황을 manifest에 기록.

    TasksLandmarker(모델 3종 로드)를 프로세스당 한 번만 만들어 전체 배치에 재사용한다
    -- 영상마다 새로 만들면 모델/GPU 컨텍스트 초기화가 지배적 비용이 된다(실측 영상당
    수십 초 중 대부분).
    """
    ranked = sorted(batch_json_paths, key=priority_score)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("a", encoding="utf-8") as mf, TasksLandmarker(fps=30.0) as landmarker:
        for json_path in ranked:
            for result in process_and_delete(json_path, landmarks_dir, landmarker):
                mf.write(json.dumps({"key": result.key, "ok": result.ok, "reason": result.reason}, ensure_ascii=False) + "\n")
                mf.flush()
                print(f"[{'OK' if result.ok else 'SKIP'}] {result.key} {result.reason}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mock-dir", type=Path, help="테스트용: API 대신 이 로컬 폴더를 묶음 소스로 사용(staging 복사)")
    ap.add_argument("--local-dir", type=Path, help="실사용: 이미 수동 다운로드+압축해제된 폴더(예: data/corpus_2025)를 재귀 처리. 복사 없이 그 자리에서 추출 후 원본 삭제")
    ap.add_argument("--landmarks-dir", type=Path, default=Path("data/landmarks"))
    ap.add_argument("--manifest", type=Path, default=Path("data/landmarks/_manifest.jsonl"))
    ap.add_argument("--staging-dir", type=Path, default=Path("data/_staging"))
    args = ap.parse_args()

    if args.local_dir:
        json_paths = local_json_paths(args.local_dir)
    elif args.mock_dir:
        json_paths = mock_download_batch(args.mock_dir, args.staging_dir)
    else:
        json_paths = download_batch(criteria={}, dest_dir=args.staging_dir)

    run(json_paths, args.landmarks_dir, args.manifest)


if __name__ == "__main__":
    main()
