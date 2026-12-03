"""Cải tiến đặc trưng cho Bài kiểm tra 3 (dùng trong 04_improvement.ipynb).

File này KHÔNG thay đổi car_preprocessing.py, để notebook 1–3 vẫn chạy ra đúng kết quả cũ.
Mọi bước đều nằm trong Pipeline: tham số nào cần học (nhóm mẫu xe hiếm, mã hóa) chỉ học trên
phần dữ liệu đang huấn luyện của từng fold, không rò rỉ sang phần kiểm định hay tập kiểm tra.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

from car_preprocessing import (FrequencyEncoder, HIGH_CARD_COLS, LOW_CARD_COLS, OTHER_NUM_COLS,
                               RANDOM_STATE, SKEWED_COLS)

REF_YEAR = 2023  # năm sản xuất lớn nhất trong dữ liệu, dùng làm mốc tính tuổi xe (hằng số, không học từ dữ liệu)
NEW_NUM_COLS = ['Tuổi xe', 'Km mỗi năm', 'Thiếu km']


class CarFeatures(BaseEstimator, TransformerMixin):
    """Thêm đặc trưng mới và gom mẫu xe hiếm.

    add_new   : thêm Tuổi xe = REF_YEAR − Năm sản xuất, Km mỗi năm = km / (tuổi + 1),
                Thiếu km = 1 nếu tin không ghi số km (trước đây bị điền trung vị nên mất thông tin này).
    rare_min  : mẫu xe xuất hiện ít hơn rare_min lần trong dữ liệu fit được gom thành "<Hãng> (hiếm)";
                0 = không gom.
    """

    def __init__(self, add_new=True, rare_min=0):
        self.add_new = add_new
        self.rare_min = rare_min

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        counts = X['Mẫu xe'].value_counts()
        self.keep_models_ = set(counts[counts >= self.rare_min].index) if self.rare_min > 0 else None
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if self.add_new:
            age = (REF_YEAR - X['Năm sản xuất']).clip(lower=0)
            X['Tuổi xe'] = age
            X['Km mỗi năm'] = X['Số Km đã đi'] / (age + 1)
            X['Thiếu km'] = X['Số Km đã đi'].isna().astype(float)
        if self.keep_models_ is not None:
            rare = ~X['Mẫu xe'].isin(self.keep_models_)
            X.loc[rare, 'Mẫu xe'] = X.loc[rare, 'Hãng'] + ' (hiếm)'
        return X


class FreqTargetEncoder(BaseEstimator, TransformerMixin):
    """Ghép mã hóa tần suất và mã hóa mục tiêu (mã hóa chéo) cho cùng các cột nhiều giá trị."""

    def fit(self, X, y):
        self.freq_ = FrequencyEncoder().fit(X)
        self.target_ = TargetEncoder(target_type='continuous', cv=5, shuffle=True, random_state=RANDOM_STATE)
        self.target_.fit(X, y)
        return self

    def fit_transform(self, X, y):
        # TargetEncoder.fit_transform dùng mã hóa chéo cho dữ liệu huấn luyện -> giá trị của một dòng
        # không tính từ chính nhãn của dòng đó
        self.freq_ = FrequencyEncoder().fit(X)
        self.target_ = TargetEncoder(target_type='continuous', cv=5, shuffle=True, random_state=RANDOM_STATE)
        return np.hstack([self.freq_.transform(X), self.target_.fit_transform(X, y)])

    def transform(self, X):
        return np.hstack([self.freq_.transform(X), self.target_.transform(X)])

    def get_feature_names_out(self, input_features=None):
        cols = list(self.freq_.columns_)
        return np.array([c + '_freq' for c in cols] + [c + '_target' for c in cols], dtype=object)


def make_high_encoder(high):
    """Mã hóa cột nhiều giá trị: 'frequency' (như BKT2), 'target', 'freq+target'."""
    if high == 'frequency':
        return FrequencyEncoder()
    if high == 'target':
        return TargetEncoder(target_type='continuous', cv=5, shuffle=True, random_state=RANDOM_STATE)
    return FreqTargetEncoder()


def build_tree_preprocessor(add_new=True, rare_min=0, high='freq+target', drop=()):
    """Tiền xử lý cho mô hình cây (không chuẩn hóa): đặc trưng mới -> điền khuyết -> mã hóa.

    drop: danh sách cột bỏ đi (lựa chọn đặc trưng).
    """
    num_cols = [c for c in SKEWED_COLS + OTHER_NUM_COLS + (NEW_NUM_COLS if add_new else []) if c not in drop]
    low_cols = [c for c in LOW_CARD_COLS if c not in drop]
    high_cols = [c for c in HIGH_CARD_COLS if c not in drop]
    columns = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), num_cols),
        ('low_cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                              ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), low_cols),
        ('high_cat', make_high_encoder(high), high_cols),
    ])
    return Pipeline([('features', CarFeatures(add_new=add_new, rare_min=rare_min)), ('columns', columns)])
