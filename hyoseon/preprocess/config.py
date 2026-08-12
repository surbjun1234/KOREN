from pathlib import Path


def find_project_root() -> Path:
    current = Path(__file__).resolve()

    while current != current.parent:

        if (current / "예시").exists() and (current / "hyoseon").exists():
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
# Avatar motion library (글로스 -> 3D 아바타)
# ==========================================================

# AIHub 코퍼스 (VM 전용, recognize/hand2 팀원 작업물 재사용)
AIHUB_LANDMARK_DIR = PROJECT_ROOT / "recognize" / "hand2" / "data" / "landmarks_aihub"

AIHUB_MORPHEME_DIR = PROJECT_ROOT / "recognize" / "hand2" / "data" / "aihub_morpheme" / "morpheme"

# recognize 인식기가 이미 검증한 11개 단어 사전 (MVP 검증 어휘)
GLOSS_VOCAB_PATH = PROJECT_ROOT / "recognize" / "test" / "preprocessed_gloss" / "gloss_vocab.json"

MOTION_LIBRARY_DIR = PROJECT_ROOT / "hyoseon" / "motion_library"

# ==========================================================
# FFMPEG
# ==========================================================

FFMPEG = PROJECT_ROOT / "hyoseon" / "ffmpeg" / "ffmpeg.exe"

# ==========================================================
# Create Folder
# ==========================================================

CLIP_DIR.mkdir(exist_ok=True)

LANDMARK_DIR.mkdir(exist_ok=True)

MOTION_LIBRARY_DIR.mkdir(exist_ok=True)