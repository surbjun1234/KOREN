"""특징 벡터 생성(2.2절 A~F) 스모크 테스트."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.preprocess.features import build_frame_features
from src.preprocess.landmarks import extract_video
from src.preprocess.normalize import normalize_sequence

VIDEO = Path(__file__).resolve().parents[3] / "예시" / "VXPAKOKS250392950.mp4"


def main() -> None:
    frames = extract_video(VIDEO)
    seq = normalize_sequence(frames, dominant_hand="right")
    features, layout = build_frame_features(seq)

    print(f"features shape: {features.shape}  (기대: (T, 545))")
    assert features.shape[1] == 545, f"차원 불일치: {features.shape[1]} != 545"

    print("\n그룹별 레이아웃:")
    for name, (s, e) in layout.items():
        block = features[:, s:e]
        nan_ratio = np.isnan(block).mean()
        print(f"  {name:12s} [{s:3d}:{e:3d}) dim={e-s:3d}  nan비율={nan_ratio:.3f}  "
              f"range=[{np.nanmin(block):.3f}, {np.nanmax(block):.3f}]")

    # B(관절각)는 라디안이므로 [0, pi] 범위여야 함
    b_s, b_e = layout["B"]
    b = features[:, b_s:b_e]
    valid_b = b[~np.isnan(b)]
    assert (valid_b >= 0).all() and (valid_b <= np.pi + 1e-3).all(), "관절각 범위 이상"
    print(f"\nB(관절각) 범위 확인 OK: [{valid_b.min():.3f}, {valid_b.max():.3f}] (라디안, [0,pi] 기대)")

    # D(법선벡터)는 단위벡터여야 함 (norm=1)
    d_s, d_e = layout["D"]
    d = features[:, d_s:d_e]
    l_normal_norm = np.linalg.norm(d[:, :3], axis=-1)
    valid_norms = l_normal_norm[~np.isnan(l_normal_norm)]
    print(f"D(법선벡터, 왼손) norm 확인: mean={valid_norms.mean():.4f} (기대 1.0)")
    assert np.allclose(valid_norms, 1.0, atol=1e-3), "법선벡터가 단위벡터 아님"

    # E_velocity 첫 프레임은 0이어야 함
    ev_s, _ = layout["E_velocity"]
    assert np.allclose(features[0, ev_s:ev_s + 162], 0.0), "속도 첫 프레임은 0이어야 함"
    print("E_velocity 첫 프레임 0 확인 OK")

    print("\n전부 통과")


if __name__ == "__main__":
    main()
