"""normalize.py 결측보간 경계 케이스 검증 (합성 데이터, MediaPipe 불필요)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.preprocess.normalize import _interp_1d_track, fill_gaps_per_point, fill_gaps_whole


def test_short_gap_interpolated():
    # 3프레임 결측(<=MAX_GAP_FRAMES=10) -> 선형보간, valid=1
    values = np.array([[0.0], [np.nan], [np.nan], [np.nan], [4.0]])
    valid = np.array([True, False, False, False, True])
    out, out_valid = _interp_1d_track(values, valid, max_gap=10)
    assert np.allclose(out[:, 0], [0, 1, 2, 3, 4]), out[:, 0]
    assert out_valid.tolist() == [1, 1, 1, 1, 1]
    print("PASS: short gap interpolated correctly")


def test_long_gap_not_interpolated():
    # 15프레임 결측(>MAX_GAP_FRAMES=10) -> 보간 안 함, valid=0 유지
    T = 17
    values = np.full((T, 1), np.nan)
    values[0, 0] = 0.0
    values[-1, 0] = 100.0
    valid = np.zeros(T, dtype=bool)
    valid[0] = True
    valid[-1] = True
    out, out_valid = _interp_1d_track(values, valid, max_gap=10)
    assert out_valid[1:-1].sum() == 0, "15프레임 결측은 채우면 안 됨"
    assert np.isnan(out[5, 0]), "긴 결측 구간은 NaN으로 남아야 함"
    print("PASS: long gap left as missing")


def test_edge_gap_not_interpolated():
    # 앞쪽 경계(문장 시작)에 걸친 결측 -> 왼쪽 앵커가 없어서 보간 불가, 그대로 결측
    values = np.array([[np.nan], [np.nan], [5.0]])
    valid = np.array([False, False, True])
    out, out_valid = _interp_1d_track(values, valid, max_gap=10)
    assert out_valid[0] == 0 and out_valid[1] == 0
    print("PASS: leading edge gap left as missing (no left anchor)")


def test_fill_gaps_per_point_shape():
    T, N = 20, 3
    xyz = np.random.randn(T, N, 3).astype(np.float32)
    conf = np.ones((T, N), dtype=np.float32)
    conf[5:8, 1] = 0  # 3프레임 결측, 포인트 1에만
    xyz[5:8, 1] = np.nan
    out_xyz, out_conf = fill_gaps_per_point(xyz, conf)
    assert out_xyz.shape == (T, N, 3)
    assert out_conf[5:8, 1].sum() == 3, "짧은 결측은 채워져야 함"
    assert out_conf[:, 0].sum() == T, "결측 없던 포인트는 그대로 전부 유효"
    print("PASS: fill_gaps_per_point shape & selective fill correct")


def test_fill_gaps_whole():
    T, N = 20, 21
    xyz = np.random.randn(T, N, 3).astype(np.float32)
    conf = np.ones(T, dtype=np.float32)
    conf[10:13] = 0  # 손 전체가 3프레임 안 보임
    xyz[10:13] = np.nan
    out_xyz, out_conf = fill_gaps_whole(xyz, conf)
    assert out_conf[10:13].sum() == 3
    assert not np.isnan(out_xyz[11]).any()
    print("PASS: fill_gaps_whole correct")


if __name__ == "__main__":
    test_short_gap_interpolated()
    test_long_gap_not_interpolated()
    test_edge_gap_not_interpolated()
    test_fill_gaps_per_point_shape()
    test_fill_gaps_whole()
    print("\n모든 테스트 통과")
