# Dự báo PM2.5 Hà Nội sau 6 giờ bằng MLP và LSTM

Nhìn 24 giờ vừa qua (PM2.5 và thời tiết) tại trạm Đại sứ quán Mỹ, Hà Nội, dự báo nồng độ PM2.5 sau 6 giờ.

**Câu hỏi chính:** mô hình đọc chuỗi theo thứ tự (LSTM) có dự báo tốt hơn mô hình không biết thứ tự (MLP) và hai mô hình cổ điển (Ridge, Random Forest) không? Vì sao?

## Cài đặt

Python 3.12, chỉ cần CPU.

```bash
python -m pip install -r requirements.txt
```

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `data/raw/pm25.csv` | PM2.5 theo giờ (µg/m³), đã gắn nhãn chất lượng |
| `data/raw/weather.csv` | Thời tiết ERA5 theo giờ của ô lưới chứa trạm |
| `data/baselines_val.csv` | Dự báo của ba mốc so sánh trên tập val |
| `data/windows/` | Cửa sổ 24 giờ do code tạo ra, không đưa lên git |
| `src/` | Code tạo cửa sổ, mô hình, training loop |
| `runs/` | Log từng epoch của mỗi lần train (CSV) |
| `notebooks/` | Hình và bảng kết quả |

`runs/` và `notebooks/` xuất hiện khi có file đầu tiên.

## Chạy

```bash
python src/windows.py            # tạo data/windows/train_val.npz và test_locked.npz, tự kiểm tra
python src/windows.py --show 3   # in thêm 3 cửa sổ ngẫu nhiên để đối chiếu tay với data/raw
python -m pytest tests           # kiểm tra căn giờ trên dữ liệu giả
```

`train_val.npz` gồm `X_train`, `y_train`, `t_train`, `X_val`, `y_val`, `t_val`, `x_mean`, `x_std`, `y_mean`, `y_std`, `features`. X đã z-score; y để nguyên µg/m³; t là giờ dự báo UTC.

## Quy ước dữ liệu

Gọi `t` là giờ dự báo. Mọi thời gian trong repo là **UTC**. Hà Nội là UTC+7.

| Biến | Lấy từ các dòng | Vì sao |
|---|---|---|
| PM2.5 | `t−24` đến `t−1` | Dòng `h` là trung bình từ `h` đến `h+1`, nên dòng `t` chưa đo xong |
| Nhiệt độ, độ ẩm, tốc độ gió, hướng gió | `t−23` đến `t` | Giá trị tức thời tại mốc giờ |
| Mưa (`precipitation`) | `t−24` đến `t−1` | Dòng `h` là tổng mưa từ `h` đến `h+1`; **lấy dòng `t` là nhìn trước tương lai** |
| Nhãn | PM2.5 ở dòng `t+6` | |

- Bỏ các giờ PM2.5 có `qc_level = invalid`. Không nội suy giờ thiếu; chỉ giữ cửa sổ có đủ 24 giờ và có nhãn.
- Hướng gió đổi sang sin và cos. Thứ tự 7 biến: PM2.5, nhiệt độ, độ ẩm, mưa, tốc độ gió, gió sin, gió cos.
- Z-score chỉ dùng mean và std của train.

| Tập | Thời gian (giờ Hà Nội) | Số cửa sổ |
|---|---|---|
| train | 2023 | 4.273 |
| val | 1–6/2024 | 3.224 |
| test | 7/2024–3/2025 | 3.974 |

Cửa sổ chỉ thuộc một tập khi cả giờ dự báo và giờ của nhãn cùng nằm trong khoảng thời gian của tập đó. Tập test chỉ chấm một lần, sau khi đã chốt cấu hình.

## Mốc so sánh

Chấm trên đúng 3.224 cửa sổ val.

| Cách dự báo | `model` | MAE (µg/m³) | RMSE (µg/m³) |
|---|---|---|---|
| Lấy PM2.5 mới nhất | `persistence` | 15,02 | 22,88 |
| Ridge | `ridge` | 12,82 | 18,93 |
| Random Forest | `random_forest` | 12,88 | 19,15 |

## Nguồn dữ liệu

- PM2.5: trạm Đại sứ quán Mỹ tại Hà Nội (AirNow), lấy qua [OpenAQ](https://openaq.org), location 7441.
- Thời tiết: ERA5 của ECMWF, lấy qua [Open-Meteo](https://open-meteo.com), giấy phép CC BY 4.0.
