# Phát triển mô hình cảnh báo sớm bất thường sức khoẻ dựa trên dữ liệu từ thiết bị đeo thông minh

> Đồ án cuối kỳ môn IE400 — Đại học Công nghệ Thông tin (UIT)

## Tổng quan

Dự án xây dựng pipeline phân tích dữ liệu sức khỏe từ thiết bị đeo tay (smartwatch/smartband), sử dụng các mô hình Machine Learning để phát hiện các bất thường sinh lý như nhịp tim cao bất thường, mức stress cao, v.v.

## Dữ liệu

| Nguồn dữ liệu                    | Mô tả                                                     | Kích thước             |
| -------------------------------- | --------------------------------------------------------- | ---------------------- |
| `wearables_health_6mo_daily.csv` | Dữ liệu tổng hợp 6 tháng từ thiết bị đeo (300 người dùng) | 55,200 bản ghi, 33 cột |

### Các chỉ số theo dõi

- **Nhịp tim**: resting HR, average HR, HRV (RMSSD)
- **Chỉ số sinh tồn**: SpO2, huyết áp (tâm thu/tâm trương)
- **Hoạt động**: số bước, quãng đường, calories, thời gian tập luyện
- **Lối sống**: caffeine, rượu bia, thời gian dùng màn hình
- **Giấc ngủ**: thời lượng, hiệu quả, độ trễ, WASO, giai đoạn giấc ngủ (REM/deep/light)
- **Nhãn thực tế**: `stress_score`, `mood`

## Notebooks

### 1. Demo mô hình (Baseline) — Logistic Regression

**File**: `notebooks/baseline-logistic-regression-demo.ipynb`

- Dữ liệu: `wearables_health_6mo_daily.csv` (300 người dùng, 6 tháng)
- 8 đặc trưng sinh tồn cốt lõi: nhịp tim nghỉ/trung bình, HRV (RMSSD), SpO2, huyết áp tâm thu/tâm trương, thời lượng ngủ, số bước
- Gán nhãn bất thường: `stress_score >= 75` → anomaly (~26.4% anomaly rate)
- Huấn luyện Logistic Regression (cân bằng trọng số lớp) → **F1 (CV 5-fold) = 0.65, ROC-AUC (test) = 0.86**
- Đóng gói mô hình (`models/baseline_logreg.joblib`) và cung cấp hàm `du_doan_bat_thuong()` trả về xác suất rủi ro & mức cảnh báo (Thấp/Trung bình/Cao)

### 2. So sánh mô hình — Logistic Regression & Random Forest

**File**: `notebooks/wearables-health-anomaly-detection.ipynb`

- Phân tích khám phá dữ liệu (EDA) trên bộ dữ liệu 55,200 bản ghi
- Trích xuất 22 đặc trưng số: HR, HRV, SpO2, huyết áp, hoạt động, giấc ngủ, lối sống
- Gán nhãn bất thường: `stress_score >= 75` → anomaly (26.4% anomaly rate)
- Huấn luyện và so sánh 2 mô hình:

| Mô hình             | Accuracy | Precision | Recall | F1   | ROC-AUC |
| ------------------- | -------- | --------- | ------ | ---- | ------- |
| Logistic Regression | 0.83     | 0.63      | 0.85   | 0.72 | 0.92    |
| Random Forest       | 0.85     | 0.80      | 0.59   | 0.68 | 0.91    |

- Đặc trưng quan trọng nhất: `sleep_duration_hours`, `hrv_rmssd_ms`, `caffeine_mg`, `screen_time_min`

## Cấu trúc thư mục

```
├── data/
│   └── wearables_health_6mo_daily.csv # Bộ dữ liệu chính
├── models/                            # Mô hình đã đóng gói (.joblib, không theo dõi bởi git)
│   └── baseline_logreg.joblib
├── notebooks/
│   ├── baseline-logistic-regression-demo.ipynb
│   └── wearables-health-anomaly-detection.ipynb
├── .gitignore
└── README.md
```

## Cài đặt & Chạy thử

```bash
# Tạo môi trường ảo
python3 -m venv .venv
source .venv/bin/activate

# Cài đặt thư viện
pip install numpy pandas matplotlib seaborn scikit-learn joblib

# Chạy notebook
jupyter notebook notebooks/
```

## Công nghệ sử dụng

- **Ngôn ngữ**: Python 3
- **Thư viện chính**: NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Joblib
- **Mô hình**: Logistic Regression, Random Forest
- **Dữ liệu**: `wearables_health_6mo_daily.csv` (55.200 bản ghi theo ngày, 300 người dùng)

## Hướng phát triển

- LSTM Autoencoder cho phát hiện bất thường không giám sát (unsupervised)
- Thêm đặc trưng chuỗi thời gian (time-series features)
- Tích hợp thêm dữ liệu từ các cảm biến khác (EDA, nhiệt độ da)
- Xây dựng hệ thống cảnh báo thời gian thực
