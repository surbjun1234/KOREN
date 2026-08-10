"""`.env` 로더. 새 의존성(python-dotenv 등) 없이 `KEY=VALUE` 줄만 읽는다."""
from __future__ import annotations

import os
from pathlib import Path

_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def _load_dotenv(path: Path = _ENV_PATH) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


def get_api_key() -> str:
    key = os.environ.get("KLI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "KLI_API_KEY가 없다. 저장소 루트에 .env 파일을 만들고 "
            "KLI_API_KEY=<발급받은 32자 키> 한 줄을 넣을 것(.env.example 참고)."
        )
    return key
