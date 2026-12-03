# Dự đoán giá ô tô cũ – Bài kiểm tra 1, 2 và 3

Đề tài: Dự đoán giá ô tô cũ trên dữ liệu có nhiều thuộc tính phân loại.

## Cấu trúc

```text
project_car_price/
├── codes/
│   ├── 01_eda.ipynb              # tiêu chí 1–6: bài toán, mục tiêu, mô tả dữ liệu, phân bố, quan hệ, bảng vấn đề dữ liệu
│   ├── 02_preprocessing.ipynb    # tiêu chí 7–9: xử lý dữ liệu, trước–sau, chia tập, mã hóa × chuẩn hóa, rò rỉ, chiến lược đánh giá
│   ├── car_preprocessing.py      # bộ tiền xử lý dùng chung (build_preprocessor)
│   ├── car_features.py           # Bài kiểm tra 3: đặc trưng mới, gom mẫu xe hiếm, mã hóa tần suất + mục tiêu
│   ├── 03_modeling.ipynb         # Bài kiểm tra 2: mô hình cơ sở, 4 mô hình × 52 cấu hình CV 5-fold, tập test, phần dư, phân tích lỗi
│   ├── 04_improvement.ipynb      # Bài kiểm tra 3: hạn chế, cải tiến đặc trưng, Extra Trees/Gradient Boosting/Voting/Stacking, Random Search, ablation, tập test, mục 10: lưu mô hình và hàm dự đoán giá
│   └── app.py                    # ứng dụng web Streamlit dự đoán giá một chiếc xe
├── data/
│   ├── car_sell_processed.csv    # dữ liệu gốc
│   ├── data_dictionary.csv       # từ điển dữ liệu (sinh từ notebook 1)
│   ├── data_issues.csv           # bảng vấn đề chất lượng dữ liệu (sinh từ notebook 1)
│   ├── car_clean.csv             # dữ liệu sau xử lý (sinh từ notebook 2)
│   ├── train.csv, test.csv       # 80/20, phân tầng theo log giá, random_state = 42
│   ├── cv_results.csv            # kết quả kiểm định chéo 52 cấu hình (sinh từ notebook 3)
│   └── bkt3_*.csv                # kết quả các thử nghiệm Bài kiểm tra 3 (sinh từ notebook 4)
├── images/                       # hình cho báo cáo (sinh khi chạy notebook)
└── report/                       # báo cáo PDF, Word, LaTeX và hướng dẫn
```

## Cách chạy

1. Cài thư viện theo `requirements.txt` ở thư mục gốc (pandas 2.3.3, scikit-learn 1.7.2 trở lên – cần `TargetEncoder`).
2. Mở Jupyter, chạy lần lượt `codes/01_eda.ipynb`, `codes/02_preprocessing.ipynb`, `codes/03_modeling.ipynb`, `codes/04_improvement.ipynb` (thư mục hiện hành là `codes/`).
3. Notebook 3: mặc định `RUN_GRID = False` đọc `data/cv_results.csv` (chạy khoảng 5–8 phút); đặt `True` để chạy lại toàn bộ lưới 52 cấu hình (khoảng 40 phút).
4. Notebook 4: mặc định `RUN_ALL = False` đọc `data/bkt3_*.csv` (chạy khoảng 3–5 phút); đặt `True` để chạy lại mọi thử nghiệm (khoảng 75 phút trên máy 2 nhân CPU). Mọi phép ngẫu nhiên cố định `random_state = 42`.

## Ứng dụng web dự đoán giá

Mở Command Prompt ở thư mục `codes` rồi chạy:

```
python -m streamlit run app.py
```

Trình duyệt mở trang `http://localhost:8501`: chọn hãng, mẫu xe, năm, số km để xem giá dự đoán. Lần đầu, nếu chưa có `models/voting_final.joblib`, ứng dụng tự huấn luyện mô hình cuối (khoảng 30–60 giây) và lưu lại. Thư mục `models/` không đưa lên GitHub vì file khoảng 90 MB.

## Kết quả chính (Bài kiểm tra 3)

| Mô hình | RMSE CV (triệu) | MAE CV (triệu) | R² CV | RMSE test | MAE test | R² test |
|---|---|---|---|---|---|---|
| Random Forest + frequency (BKT2) | 485 ± 153 | 103,5 ± 11,6 | 0,965 | 396,8 | 96,3 | 0,967 |
| Voting (Extra Trees + Gradient Boosting tối ưu) | 386 ± 168 | 89,1 ± 9,6 | 0,975 | 304,5 | 83,8 | 0,975 |

## Nhóm cần tự bổ sung

- Nguồn dữ liệu (đường dẫn, ngày thu thập, giấy phép) ở mục 2 của notebook 1 và trong báo cáo.
- Lịch sử commit Git hoặc nhật ký công việc có ngày của từng thành viên.
