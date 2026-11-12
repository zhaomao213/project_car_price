"""Bộ tiền xử lý dùng chung cho đề tài dự đoán giá ô tô cũ.

Nội dung giống mục 4 của 02_preprocessing.ipynb, tách ra file riêng để
03_modeling.ipynb dùng lại (import) mà không phải chép lại mã.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler, TargetEncoder)

RANDOM_STATE = 42
TARGET = 'Giá'

SKEWED_COLS = ['Số Km đã đi']
OTHER_NUM_COLS = ['Năm sản xuất', 'Dung tích xi lanh (L)', 'Số cửa', 'Số chỗ ngồi']
LOW_CARD_COLS = ['Xuất xứ', 'Dòng xe', 'Hộp số', 'Dẫn động', 'Nhiên liệu', 'Màu ngoại thất', 'Màu nội thất']
HIGH_CARD_COLS = ['Hãng', 'Mẫu xe', 'Tỉnh']
FEATURES = SKEWED_COLS + OTHER_NUM_COLS + LOW_CARD_COLS + HIGH_CARD_COLS


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Mã hóa tần suất: thay mỗi giá trị bằng tỉ lệ xuất hiện của nó trong tập huấn luyện."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.freq_ = {c: X[c].value_counts(normalize=True) for c in self.columns_}  # chỉ học từ dữ liệu fit
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_)
        # giá trị chưa gặp khi huấn luyện -> tần suất 0
        return np.column_stack([X[c].map(self.freq_[c]).fillna(0).to_numpy(dtype=float) for c in self.columns_])

    def get_feature_names_out(self, input_features=None):
        return np.array([c + '_freq' for c in self.columns_], dtype=object)


def make_scaler(scaling):
    """Bộ chuẩn hóa theo tên; 'none' giữ nguyên thang đo (dùng cho Random Forest)."""
    return {'none': 'passthrough', 'standard': StandardScaler(), 'minmax': MinMaxScaler(),
            'robust': RobustScaler(), 'log': StandardScaler()}[scaling]


def make_encoder(encoding):
    """Bộ mã hóa cho các cột phân loại nhiều giá trị (Hãng, Mẫu xe, Tỉnh)."""
    return {
        'onehot': OneHotEncoder(handle_unknown='ignore', sparse_output=False),
        'ordinal': OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1),
        'target': TargetEncoder(target_type='continuous', cv=5, shuffle=True, random_state=RANDOM_STATE),
        'frequency': FrequencyEncoder(),
    }[encoding]


def build_preprocessor(encoding, scaling):
    """Ghép toàn bộ tiền xử lý thành một ColumnTransformer; chỉ được fit trên dữ liệu huấn luyện."""
    km_steps = [('impute', SimpleImputer(strategy='median'))]
    if scaling == 'log':
        km_steps.append(('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')))
    km_steps.append(('scale', make_scaler(scaling)))

    high_steps = [('encode', make_encoder(encoding))]
    if encoding != 'onehot':  # cột one-hot đã là 0/1, không chuẩn hóa
        high_steps.append(('scale', make_scaler(scaling)))

    return ColumnTransformer([
        ('km', Pipeline(km_steps), SKEWED_COLS),
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', make_scaler(scaling))]), OTHER_NUM_COLS),
        ('low_cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                              ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), LOW_CARD_COLS),
        ('high_cat', Pipeline(high_steps), HIGH_CARD_COLS),
    ])
