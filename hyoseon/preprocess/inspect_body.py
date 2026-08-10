import numpy as np
from pathlib import Path

# 프로젝트 루트(KOREN)
ROOT = Path(__file__).resolve().parents[2]

# 팀원이 생성한 npz 읽기
npz_path = ROOT / "recognize" / "test" / "preprocessed" / "VXPAKOKS250392950.npz"

print(npz_path)

data = np.load(npz_path)

print("\n===== Keys =====")
print(data.files)

print("\n===== Shape =====")
for k in data.files:
    print(f"{k}: {data[k].shape}")

print("\n===== BODY =====")

body = data["body"]

print(body.shape)

print("\nFrame0")

print(body[0])