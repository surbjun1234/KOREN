from pathlib import Path


def find_project_root() -> Path:
    current = Path(__file__).resolve()

    while current != current.parent:

        if (current / "예시").exists() and (current / "models").exists():
            return current

        current = current.parent

    raise FileNotFoundError("KOREN 프로젝트를 찾을 수 없습니다.")


# ==========================================================
# Project
# ==========================================================

PROJECT_ROOT = find_project_root()

# ==========================================================
# Folder
# ==========================================================

EXAMPLE_DIR = PROJECT_ROOT / "예시"

MODEL_DIR = PROJECT_ROOT / "models"

CLIP_DIR = PROJECT_ROOT / "hyoseon" / "clips"

LANDMARK_DIR = PROJECT_ROOT / "hyoseon" / "landmark"

UNITY_DIR = PROJECT_ROOT / "hyoseon" / "unity"

# ==========================================================
# FFMPEG
# ==========================================================

FFMPEG = PROJECT_ROOT / "hyoseon" / "ffmpeg" / "ffmpeg.exe"

# ==========================================================
# Create Folder
# ==========================================================

CLIP_DIR.mkdir(exist_ok=True)

LANDMARK_DIR.mkdir(exist_ok=True)