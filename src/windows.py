"""Tạo cửa sổ 24 giờ để dự báo PM2.5 sau 6 giờ.

Chạy từ thư mục gốc của repo:
    python src/windows.py            # tạo data/windows/*.npz và tự kiểm tra
    python src/windows.py --show 3   # in thêm 3 cửa sổ ngẫu nhiên để đối chiếu tay

Ý chính: dựng bảng "đã biết" theo giờ, trong đó dòng h chỉ chứa những gì đã biết
tại giờ h. Sau đó cửa sổ của giờ dự báo t là 24 dòng h = t−23 .. t của bảng này.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

REPO = Path(__file__).resolve().parents[1]
WINDOW = 24     # số giờ nhìn lại
HORIZON = 6     # dự báo sau bao nhiêu giờ
FEATURES = ["pm25", "temp", "humidity", "rain", "wind_speed", "wind_sin", "wind_cos"]

# Ranh giới các tập theo giờ Hà Nội, dạng [bắt đầu, kết thúc)
SPLITS = {
    "train": ("2023-01-01", "2024-01-01"),
    "val": ("2024-01-01", "2024-07-01"),
    "test": ("2024-07-01", "2025-04-01"),
}
EXPECTED = {"train": 4273, "val": 3224, "test": 3974}


def build_known_table(pm: pd.DataFrame, wx: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Trả về (bảng đã biết, PM2.5 theo giờ), cùng một lưới giờ UTC liên tục.

    - pm: cột utc, value, qc_level. Dòng h là trung bình PM2.5 từ h đến h+1.
    - wx: cột utc và các biến ERA5. Nhiệt độ, độ ẩm, gió là giá trị tức thời tại h;
      precipitation ở dòng h là tổng mưa từ h đến h+1.
    """
    pm = pm[pm.qc_level != "invalid"]            # bỏ số đo hỏng, không nội suy
    pm25 = pd.Series(pm.value.values, index=pd.to_datetime(pm.utc, utc=True))
    wx = wx.set_index(pd.to_datetime(wx.utc, utc=True))
    assert pm25.index.is_unique and wx.index.is_unique

    start = min(pm25.index.min(), wx.index.min())
    end = max(pm25.index.max(), wx.index.max())
    hours = pd.date_range(start, end, freq="h")  # lưới liên tục: giờ thiếu thành NaN
    pm25 = pm25.reindex(hours)
    wx = wx.reindex(hours)

    direction = np.deg2rad(wx.wind_direction_10m)
    known = pd.DataFrame({
        # Dời một dòng: tại giờ h, số PM2.5 mới nhất đã đo xong là số ghi ở h−1
        "pm25": pm25.shift(1),
        "temp": wx.temperature_2m,
        "humidity": wx.relative_humidity_2m,
        # Dời một dòng: tại giờ h, mưa đã biết là mưa từ h−1 đến h
        "rain": wx.precipitation.shift(1),
        "wind_speed": wx.wind_speed_10m,
        # Hướng gió 359° và 1° gần nhau, nên đổi sang sin và cos thay vì để số độ
        "wind_sin": np.sin(direction),
        "wind_cos": np.cos(direction),
    }, index=hours)
    return known[FEATURES], pm25


def split_of(times_utc: pd.DatetimeIndex) -> np.ndarray:
    """Tên tập của mỗi mốc giờ, theo giờ Hà Nội; ngoài mọi tập thì là chuỗi rỗng."""
    local = times_utc.tz_convert("Asia/Ho_Chi_Minh").tz_localize(None)
    out = np.full(len(times_utc), "", dtype=object)
    for name, (a, b) in SPLITS.items():
        out[(local >= pd.Timestamp(a)) & (local < pd.Timestamp(b))] = name
    return out


def make_windows(known: pd.DataFrame, pm25: pd.Series) -> dict[str, dict[str, np.ndarray]]:
    """Cắt cửa sổ và chia tập. Trả về {tập: {"X", "y", "t"}}, X chưa chuẩn hóa."""
    values = known.to_numpy(dtype=np.float64)                    # (số giờ, 7)
    # Cửa sổ thứ i gồm các dòng i .. i+23, tức giờ dự báo t là dòng i+23
    X = sliding_window_view(values, WINDOW, axis=0).transpose(0, 2, 1)   # (N, 24, 7)
    t = known.index[WINDOW - 1:]
    # Nhãn: PM2.5 ghi ở t+6. Giờ cuối lưới không có nhãn thì để NaN
    y = pm25.reindex(t + pd.Timedelta(hours=HORIZON)).to_numpy()

    complete = ~np.isnan(X).any(axis=(1, 2)) & ~np.isnan(y)      # đủ 24 giờ và có nhãn
    split_t = split_of(t)
    # Giờ dự báo và giờ của nhãn phải cùng một tập, để tập sau không lọt vào tập trước
    same = split_t == split_of(t + pd.Timedelta(hours=HORIZON))

    out = {}
    for name in SPLITS:
        keep = complete & same & (split_t == name)
        out[name] = {"X": X[keep].copy(), "y": y[keep].reshape(-1, 1), "t": t[keep]}
    return out


def standardize(sets: dict) -> dict[str, np.ndarray]:
    """Z-score X của mọi tập bằng mean và std tính trên train. Trả về các thống kê."""
    flat = sets["train"]["X"].reshape(-1, len(FEATURES))
    stats = {
        "x_mean": flat.mean(axis=0),
        "x_std": flat.std(axis=0),
        "y_mean": sets["train"]["y"].mean(keepdims=True),
        "y_std": sets["train"]["y"].std(keepdims=True),
    }
    for s in sets.values():
        s["X_raw"] = s["X"]
        s["X"] = ((s["X"] - stats["x_mean"]) / stats["x_std"]).astype(np.float32)
    return stats


def check(sets: dict, stats: dict, pm25: pd.Series, known: pd.DataFrame) -> None:
    """Các kiểm tra bắt buộc; sai một cái là dừng."""
    counts = {k: len(v["y"]) for k, v in sets.items()}
    assert counts == EXPECTED, f"số cửa sổ {counts}, cần {EXPECTED}"

    H = pd.Timedelta(hours=1)
    for name, s in sets.items():
        t = s["t"]
        # Không có giờ dự báo nào xuất hiện hai lần, và các tập không chồng nhau
        assert t.is_unique and t.is_monotonic_increasing
        # Dòng cuối của cửa sổ: PM2.5 là số ghi ở t−1, nhiệt độ ở t, mưa ở t−1
        last = s["X_raw"][:, -1, :]
        assert np.array_equal(last[:, 0], pm25.reindex(t - H).to_numpy())
        assert np.array_equal(last[:, 1], known.temp.reindex(t).to_numpy())
        # Dòng đầu: PM2.5 là số ghi ở t−24
        assert np.array_equal(s["X_raw"][:, 0, 0], pm25.reindex(t - 24 * H).to_numpy())
        # Nhãn là PM2.5 ghi ở t+6
        assert np.array_equal(s["y"][:, 0], pm25.reindex(t + HORIZON * H).to_numpy())
    assert sets["train"]["t"].max() < sets["val"]["t"].min()
    assert sets["val"]["t"].max() < sets["test"]["t"].min()

    # Sau chuẩn hóa, train có mean ≈ 0 và std ≈ 1; val và test thì không bắt buộc.
    # Tính bằng float64: cộng dồn 700 nghìn số float32 tự nó đã lệch cỡ 1e-4
    flat = sets["train"]["X"].reshape(-1, len(FEATURES)).astype(np.float64)
    assert np.allclose(flat.mean(axis=0), 0, atol=1e-4)
    assert np.allclose(flat.std(axis=0), 1, atol=1e-4)
    assert (stats["x_std"] > 0).all()


def save(sets: dict, stats: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    as_utc = lambda t: t.tz_convert("UTC").tz_localize(None).to_numpy().astype("datetime64[s]")
    common = {**{k: v.astype(np.float32) for k, v in stats.items()}, "features": np.array(FEATURES)}
    np.savez(out_dir / "train_val.npz", **common,
             **{f"{k}_{name}": (as_utc(s["t"]) if k == "t" else s[k])
                for name in ("train", "val") for s in [sets[name]] for k in ("X", "y", "t")})
    # Tập test để riêng: chỉ mở một lần, sau khi đã chốt cấu hình
    s = sets["test"]
    np.savez(out_dir / "test_locked.npz", **common, X_test=s["X"], y_test=s["y"], t_test=as_utc(s["t"]))


def show(sets: dict, pm25: pd.Series, n: int, seed: int = 0) -> None:
    """In n cửa sổ train ngẫu nhiên, kèm giờ Hà Nội, để đối chiếu với file CSV gốc."""
    rng = np.random.default_rng(seed)
    s = sets["train"]
    for i in rng.choice(len(s["y"]), size=n, replace=False):
        t = s["t"][i]
        rows = pd.date_range(t - pd.Timedelta(hours=WINDOW - 1), t, freq="h")
        table = pd.DataFrame(s["X_raw"][i], columns=FEATURES, index=rows.tz_convert("Asia/Ho_Chi_Minh"))
        table.index.name = "dòng h (giờ HN)"
        target = t + pd.Timedelta(hours=HORIZON)
        print(f"\n=== Cửa sổ #{i}: giờ dự báo t = {t.tz_convert('Asia/Ho_Chi_Minh'):%Y-%m-%d %H:%M} giờ HN"
              f" ({t:%Y-%m-%d %H:%M} UTC)")
        print("pm25 và rain ở dòng h lấy từ dòng h−1 của file gốc; các biến khác lấy đúng dòng h")
        print(table.round(3).to_string())
        print(f"Nhãn y = {s['y'][i, 0]} = PM2.5 dòng {target:%Y-%m-%d %H:%M} UTC của pm25.csv")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # terminal Windows mặc định không in được tiếng Việt
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "windows")
    ap.add_argument("--show", type=int, default=0, help="số cửa sổ in ra để đối chiếu tay")
    args = ap.parse_args()

    known, pm25 = build_known_table(pd.read_csv(args.raw / "pm25.csv"), pd.read_csv(args.raw / "weather.csv"))
    sets = make_windows(known, pm25)
    stats = standardize(sets)
    check(sets, stats, pm25, known)
    save(sets, stats, args.out)

    for name, s in sets.items():
        local = s["t"].tz_convert("Asia/Ho_Chi_Minh")
        print(f"{name:5s} X {s['X'].shape}  y {s['y'].shape}  {local.min():%Y-%m-%d %H:%M} → {local.max():%Y-%m-%d %H:%M} giờ HN")
    print("mean train:", dict(zip(FEATURES, stats["x_mean"].round(3).tolist())))
    print("std  train:", dict(zip(FEATURES, stats["x_std"].round(3).tolist())))
    print(f"y train: mean {stats['y_mean'].item():.2f}, std {stats['y_std'].item():.2f} µg/m³")
    print(f"Đã ghi {args.out / 'train_val.npz'} và {args.out / 'test_locked.npz'}; mọi kiểm tra đều qua")
    if args.show:
        show(sets, pm25, args.show)


if __name__ == "__main__":
    main()
