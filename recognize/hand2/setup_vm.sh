#!/usr/bin/env bash
# HPC VM(Ubuntu 16.04, V100, 드라이버 455.23/CUDA 11.1) 최초 세팅.
# 16.04 apt엔 git 없고, deadsnakes PPA도 xenial 지원 끊겨서 miniforge(자체 내장 Python)로 우회.
# pip 최신 torch/transformers는 드라이버보다 새 CUDA를 요구해 못 씀 -- requirements.txt에 고정된
# torch==1.12.1+cu102가 이 드라이버로 받을 수 있는 마지막 CUDA wheel이다.
set -euo pipefail

sudo apt update
sudo apt install -y git cmake build-essential

if [ ! -d "$HOME/miniforge3" ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
fi
source "$HOME/miniforge3/etc/profile.d/conda.sh"

conda create -y -n hand2 python=3.10
conda activate hand2

# pillow/sentencepiece/ml_dtypes는 pip 소스빌드가 이 배포판에서 잘 안 됨 -- conda-forge 바이너리로.
mamba install -y -c conda-forge pillow sentencepiece ml_dtypes

# conda 환경의 최신 libstdc++가 시스템 것(GLIBCXX 구버전)보다 우선하게 고정 -- 안 하면
# mediapipe -> pillow -> libLerc.so.4가 GLIBCXX_3.4.29 없다고 죽는다.
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
echo 'export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH' > "$CONDA_PREFIX/etc/conda/activate.d/libstdcxx.sh"
conda deactivate && conda activate hand2

pip install -r "$(dirname "$0")/requirements.txt"

python -c "
import torch, mediapipe, transformers, cv2
print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())
print('mediapipe', mediapipe.__version__, 'transformers', transformers.__version__, 'cv2', cv2.__version__)
"
