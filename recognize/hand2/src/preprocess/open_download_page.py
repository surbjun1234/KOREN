"""API 가이드(자료/데이터셋/오픈 에이피아이 가이드.pdf) Python 예시를 그대로 재현.

호출 결과가 (실제로는 버그가 아니라 의도된 동작으로) 브라우저에서 열어야 하는 URL이라,
이 스크립트는 **GUI 화면이 있는 세션에서** 실행해야 한다 -- SSH(화면 없음)로는 안 됨.
VM이면 Horizon Client 원격 데스크톱 안의 터미널에서 실행할 것.

사용법: python -m src.preprocess.open_download_page
"""
from __future__ import annotations

import webbrowser

import requests

from src.config import get_api_key

API_URL = "https://kli.korean.go.kr/restapi/v1/corpus/download"


def main() -> None:
    key = get_api_key()
    resp = requests.get(f"{API_URL}?keyVal={key}")
    if resp.status_code != 200:
        raise RuntimeError(f"API 응답 오류: {resp.text}")
    download_url = resp.text.strip()
    print("브라우저 여는 중...")
    webbrowser.open(download_url)


if __name__ == "__main__":
    main()
