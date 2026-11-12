# Dự đoán giá ô tô cũ – Bài kiểm tra 1 và 2

Đề tài: Dự đoán giá ô tô cũ trên dữ liệu có nhiều thuộc tính phân loại.

## Cấu trúc

```text
project_car_price/
├── codes/
│   ├── 01_eda.ipynb              # tiêu chí 1–6: bài toán, mục tiêu, mô tả dữ liệu, phân bố, quan hệ, bảng vấn đề dữ liệu
│   ├── 02_preprocessing.ipynb    # tiêu chí 7–9: xử lý dữ liệu, trước–sau, chia tập, mã hóa × chuẩn hóa, rò rỉ, chiến lược đánh giá
│   ├── car_preprocessing.py      # bộ tiền xử lý dùng chung (build_preprocessor)
│   └── 03_modeling.ipynb         # Bài kiểm tra 2: mô hình cơ sở, 4 mô hình × 52 cấu hình CV 5-fold, tập test, phần dư, phân tích lỗi
├── data/
│   ├── car_sell_processed.csv    # dữ liệu gốc
│   ├── data_dictionary.csv       # từ điển dữ liệu (sinh từ notebook 1)
│   ├── data_issues.csv           # bảng vấn đề chất lượng dữ liệu (sinh từ notebook 1)
│   ├── car_clean.csv             # dữ liệu sau xử lý (sinh từ notebook 2)
│   ├── train.csv, test.csv       # 80/20, phân tầng theo log giá, random_state = 42
│   └── cv_results.csv            # kết quả kiểm định chéo 52 cấu hình (sinh từ notebook 3)
└── images/                       # hình cho báo cáo (sinh khi chạy notebook)
```

## Cách chạy

1. Cài thư viện theo `requirements.txt` ở thư mục gốc (pandas 2.3.3, scikit-learn 1.7.2 trở lên – cần `TargetEncoder`).
2. Mở Jupyter, chạy lần lượt `codes/01_eda.ipynb`, `codes/02_preprocessing.ipynb`, `codes/03_modeling.ipynb` (thư mục hiện hành là `codes/`).
3. Notebook 3: mặc định `RUN_GRID = False` đọc `data/cv_results.csv` (chạy khoảng 5–8 phút); đặt `True` để chạy lại toàn bộ lưới 52 cấu hình (khoảng 40 phút).

## Nhóm cần tự bổ sung

- Nguồn dữ liệu (đường dẫn, ngày thu thập, giấy phép) ở mục 2 của notebook 1 và trong báo cáo.
- Bảng phân công và lịch sử commit Git của từng thành viên.
- Phạm vi sử dụng công cụ AI trong báo cáo.
