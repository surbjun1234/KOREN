"""④(한국어→글로스) 스텁 서버 -- VM<->Unity 통신 파이프를 먼저 연결/검증하기 위한 임시
구현. 진짜 KoBART kor2gloss 모델은 아직 학습되지 않았으므로(체크포인트 없음), 텍스트에
아는 글로스 키워드가 있으면 그 등장 순서대로 gloss_sequence를 구성하는 규칙 기반 스텁을
대신 쓴다. 나중에 KoBART가 학습되면 translate() 안의 스텁 로직만 실제 모델 추론으로
교체하면 된다 (엔드포인트/스키마는 그대로 유지).

실행: uvicorn src.server.serve:app --host 127.0.0.1 --port 8765 (recognize/hand2/ 에서)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # recognize/hand2/

from fastapi import FastAPI
from pydantic import BaseModel

from src.contracts.avatar_contract import build_payload

app = FastAPI(title="KOREN kor2gloss stub server")

# 2026-08-15: 아바타 모션 데이터 소스를 MediaPipe -> OpenPose로 바꾸면서 모션 라이브러리가
# 3개(사람/병원/가다) 하드코딩 -> SEN 코퍼스 전체 커버리지인 318개로 늘어남(트러블슈팅
# 로그 #31 참고). 여기도 하드코딩 대신 그 318개 글로스 폴더를 그대로 읽어서 "아는 글로스"
# 목록으로 쓴다 -- Unity StreamingAssets/MotionLibrary/를 만들 때 쓴 원본과 같은 파일
# (hyoseon/motion_library_openpose/), 새 글로스가 추가되면 재시작만 하면 자동 반영됨.
GLOSS_LIBRARY_DIR = Path(__file__).resolve().parents[4] / "hyoseon" / "motion_library_openpose"
KNOWN_GLOSSES: list[str] = sorted((p.stem for p in GLOSS_LIBRARY_DIR.glob("*.json")), key=len, reverse=True)
# 형태소 분석 없는 스텁이라 자주 쓰는 활용형 몇 개만 원형 글로스로 직접 매핑해둔다.
CONJUGATION_MAP: dict[str, str] = {
    "가요": "가다", "갑니다": "가다", "간다": "가다",
}


class TranslateRequest(BaseModel):
    text: str


def _match_glosses(text: str) -> list[str]:
    # 텍스트에 등장하는 순서대로 아는 글로스(활용형 매핑 + 318어휘 원형 그대로)를 뽑는다 --
    # 실제 번역이 아니라 파이프 연결 검증용 스텁. 긴 후보부터 먼저 매칭시키고 이미 매칭에
    # 쓰인 글자 위치는 "소비됨"으로 표시해서, 짧은 글로스가 이미 매칭된 긴 글로스 안의
    # 부분 문자열로 또 잡히는 걸 막는다(2026-08-15, 사용자 리포트: "하나"를 보냈는데
    # "나"까지 같이 잡힘 등). "기본요금"에서 "기본"이 잡히는 것처럼 활용형/조사가 붙은
    # 경우의 매칭은 그대로 유지된다(그건 하나의 후보가 부분 매칭되는 정상 케이스라
    # consumed 충돌이 없음).
    candidates = list(CONJUGATION_MAP.items()) + [(g, g) for g in KNOWN_GLOSSES]
    candidates.sort(key=lambda x: len(x[0]), reverse=True)  # 긴 후보 먼저 선점

    consumed = [False] * len(text)
    found: list[tuple[int, str]] = []
    for surface, root in candidates:
        start = 0
        while True:
            idx = text.find(surface, start)
            if idx == -1:
                break
            span = range(idx, idx + len(surface))
            if not any(consumed[i] for i in span):
                found.append((idx, root))
                for i in span:
                    consumed[i] = True
            start = idx + 1
    found.sort(key=lambda x: x[0])

    gloss_ids: list[str] = []
    for _, g in found:
        if g not in gloss_ids:
            gloss_ids.append(g)
    if not gloss_ids:
        gloss_ids = ["사람"]  # 아무것도 못 찾으면 안전하게 하나라도 재생되게 폴백
    return gloss_ids


def _translate(text: str) -> dict:
    gloss_ids = _match_glosses(text)
    payload = build_payload(
        source_text=text,
        gloss_ids=gloss_ids,
        express_codes=["s"] * len(gloss_ids),
        sentence_type="statement",
    )
    return payload.to_dict()


@app.post("/translate")
def translate(req: TranslateRequest) -> dict:
    return _translate(req.text)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "known_gloss_count": len(KNOWN_GLOSSES)}
