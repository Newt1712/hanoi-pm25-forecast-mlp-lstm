"""Kiểm tra căn giờ của cửa sổ trên dữ liệu giả, không cần file thật.

Mỗi biến được gán đúng bằng số thứ tự của giờ, nên nhìn giá trị là biết nó lấy từ dòng nào.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import windows as w  # noqa: E402

HOURS = pd.date_range("2023-01-01 00:00", periods=200, freq="h", tz="UTC")
IDX = np.arange(len(HOURS), dtype=float)


def fake(pm_qc=None):
    pm = pd.DataFrame({"utc": HOURS.astype(str), "value": IDX, "qc_level": pm_qc or ["ok"] * len(HOURS)})
    wx = pd.DataFrame({
        "utc": HOURS.astype(str), "temperature_2m": IDX + 1000, "relative_humidity_2m": IDX + 2000,
        "precipitation": IDX + 3000, "wind_speed_10m": IDX + 4000, "wind_direction_10m": 90.0,
    })
    return w.build_known_table(pm, wx)


def windows_of(known, pm25):
    """Mọi cửa sổ đủ dữ liệu, không chia tập: (X, y, chỉ số giờ dự báo)."""
    X = np.lib.stride_tricks.sliding_window_view(known.to_numpy(), w.WINDOW, axis=0).transpose(0, 2, 1)
    t_idx = np.arange(w.WINDOW - 1, len(known))
    y = pm25.reindex(known.index[t_idx] + pd.Timedelta(hours=w.HORIZON)).to_numpy()
    ok = ~np.isnan(X).any(axis=(1, 2)) & ~np.isnan(y)
    return X[ok], y[ok], t_idx[ok]


def test_each_variable_comes_from_the_right_hour():
    X, y, t = windows_of(*fake())
    pm, temp, rain = X[:, :, 0], X[:, :, 1], X[:, :, 3]
    assert np.array_equal(pm[:, -1], t - 1)            # PM2.5 mới nhất là số ghi ở t−1
    assert np.array_equal(pm[:, 0], t - 24)            # PM2.5 cũ nhất là số ghi ở t−24
    assert np.array_equal(temp[:, -1], t + 1000)       # nhiệt độ tức thời tại t
    assert np.array_equal(rain[:, -1], t - 1 + 3000)   # mưa của giờ t−1 → t, không phải t → t+1
    assert np.array_equal(y, t + 6)                    # nhãn là PM2.5 ghi ở t+6
    assert np.allclose(X[:, :, 5], 1) and np.allclose(X[:, :, 6], 0, atol=1e-12)  # gió 90°: sin 1, cos 0


def test_invalid_hour_removes_every_window_that_touches_it():
    qc = ["ok"] * len(HOURS)
    qc[100] = "invalid"
    _, _, t = windows_of(*fake(qc))
    # Số ghi ở giờ 100 được dùng làm biến khi t = 101..124 và làm nhãn khi t = 94
    used = set(range(101, 125)) | {94}
    assert used.isdisjoint(t)
    assert {93, 95, 100, 125}.issubset(t)


def test_window_and_label_never_cross_splits():
    hours = pd.DatetimeIndex(["2023-12-31 16:00", "2023-12-31 17:00"], tz="UTC")  # 23:00 và 00:00 giờ HN
    assert list(w.split_of(hours)) == ["train", "val"]
    # Giờ dự báo 23:00 ngày 31/12 có nhãn ở 2024 nên bị loại khỏi cả hai tập
    t = pd.DatetimeIndex(["2023-12-31 16:00"], tz="UTC")
    assert w.split_of(t)[0] != w.split_of(t + pd.Timedelta(hours=6))[0]
