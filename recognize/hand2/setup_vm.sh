#!/usr/bin/env bash
# HPC VM(Ubuntu 22.04, V100, 드라이버 550.90/CUDA 12.4) 최초 세팅.
# miniforge로 격리된 Python 3.10 환경 사용 -- 시스템 python 버전과 무관하게 재현 가능.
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

pip install -r "$(dirname "$0")/requirements.txt"

python -c "
import torch, mediapipe, transformers, cv2
print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())
print('mediapipe', mediapipe.__version__, 'transformers', transformers.__version__, 'cv2', cv2.__version__)
"
