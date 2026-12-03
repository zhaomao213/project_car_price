"""Ứng dụng web dự đoán giá ô tô cũ (Streamlit).

Chạy (mở Command Prompt ở thư mục codes):
    python -m streamlit run app.py

Ứng dụng dùng mô hình cuối của Bài kiểm tra 3: Voting (Extra Trees + Gradient Boosting đã tối ưu).
- Nếu đã có file ../models/voting_final.joblib (sinh ở mục 10 của 04_improvement.ipynb) thì đọc file đó.
- Nếu chưa có, ứng dụng tự huấn luyện lại mô hình từ ../data/train.csv với siêu tham số tốt nhất
  đã lưu trong ../data/bkt3_search_*.csv (khoảng 30–60 giây, chỉ một lần) rồi lưu file.
"""
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))  # để đọc được car_features.py, car_preprocessing.py khi chạy từ thư mục khác

from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, VotingRegressor
from sklearn.pipeline import Pipeline

from car_features import build_tree_preprocessor
from car_preprocessing import FEATURES, RANDOM_STATE, TARGET

DATA_DIR = CODE_DIR.parent / 'data'
MODEL_PATH = CODE_DIR.parent / 'models' / 'voting_final.joblib'
MAPE_TEST = 8.4  # sai số tương đối trung bình của mô hình cuối trên tập kiểm tra (Bài kiểm tra 3)
NUM_SPECS = ['Dung tích xi lanh (L)', 'Số cửa', 'Số chỗ ngồi']
CAT_SPECS = ['Xuất xứ', 'Dòng xe', 'Hộp số', 'Dẫn động', 'Nhiên liệu']
INT_PARAMS = ['prep__features__rare_min', 'model__min_samples_leaf', 'model__max_depth', 'model__max_iter',
              'model__max_leaf_nodes']

st.set_page_config(page_title='Dự đoán giá ô tô cũ', page_icon='🚗', layout='wide')


# ---------------------------------------------------------------- dữ liệu và mô hình
@st.cache_data
def load_train():
    return pd.read_csv(DATA_DIR / 'train.csv')


def best_params(file):
    # dòng đầu của bảng Random Search (đã sắp xếp theo RMSE kiểm định chéo tăng dần)
    row = pd.read_csv(DATA_DIR / file).iloc[0]
    out = {}
    for k in row.index:
        if k.startswith('prep__') or k.startswith('model__'):
            v = row[k]
            if pd.isna(v) or v == 'None':
                out[k] = None
            else:
                out[k] = int(float(v)) if k in INT_PARAMS else float(v)
    return out


def build_final_model():
    # giống hàm final_model() trong 04_improvement.ipynb
    members = []
    for name, file, cls, base in [
        ('et', 'bkt3_search_et.csv', ExtraTreesRegressor, dict(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)),
        ('hgb', 'bkt3_search_hgb.csv', HistGradientBoostingRegressor, dict(random_state=RANDOM_STATE)),
    ]:
        p = best_params(file)
        model_params = {k.replace('model__', ''): v for k, v in p.items() if k.startswith('model__')}
        prep = build_tree_preprocessor(add_new=True, rare_min=p['prep__features__rare_min'], high='freq+target')
        members.append((name, Pipeline([('prep', prep), ('model', cls(**base, **model_params))])))
    return VotingRegressor(members)


@st.cache_resource(show_spinner=False)
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH), 'đọc từ file ' + MODEL_PATH.name
    train = load_train()
    model = build_final_model().fit(train[FEATURES], np.log1p(train[TARGET]))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    return model, 'vừa huấn luyện từ train.csv và lưu vào ' + MODEL_PATH.name


def predict(model, rows):
    X = pd.DataFrame(rows).reindex(columns=FEATURES)
    return np.expm1(model.predict(X))  # mô hình học trên log(1 + giá)


def fmt_price(trieu):
    # 473 -> "473 triệu", 1234 -> "1,23 tỷ"
    if trieu >= 1000:
        return ('%.2f tỷ' % (trieu / 1000)).replace('.', ',')
    return '{:,.0f} triệu'.format(trieu).replace(',', '.')


def mode_or(series, default):
    s = series.dropna()
    return s.mode().iloc[0] if len(s) else default


# ---------------------------------------------------------------- giao diện
train = load_train()
with st.spinner('Đang tải mô hình (lần đầu có thể mất 30–60 giây)...'):
    model, model_source = load_model()

st.title('🚗 Dự đoán giá ô tô cũ')
st.caption('Nhóm 12 – Học máy – Mô hình Voting (Extra Trees + Gradient Boosting), học từ %s tin rao. '
           'Sai số trung bình trên tập kiểm tra khoảng %s%%.' % (format(len(train), ',').replace(',', '.'), str(MAPE_TEST).replace('.', ',')))

left, right = st.columns([1, 1.25], gap='large')

with left:
    st.subheader('Thông tin xe')
    brands = list(train['Hãng'].value_counts().index)
    brand = st.selectbox('Hãng', brands, index=brands.index('Toyota') if 'Toyota' in brands else 0)
    models_of_brand = list(train.loc[train['Hãng'] == brand, 'Mẫu xe'].value_counts().index)
    model_name = st.selectbox('Mẫu xe', models_of_brand,
                              help='Danh sách xếp theo số tin rao, mẫu xe phổ biến ở trên')
    same_model = train[train['Mẫu xe'] == model_name]

    c1, c2 = st.columns(2)
    year_min, year_max = int(train['Năm sản xuất'].min()), int(train['Năm sản xuất'].max())
    default_year = int(same_model['Năm sản xuất'].median()) if len(same_model) else 2018
    year = c1.number_input('Năm sản xuất', year_min, year_max, default_year, step=1)
    km_unknown = c2.checkbox('Không rõ số km', value=False)
    km = c2.number_input('Số km đã đi', 0, 1_000_000, 60_000, step=5_000, disabled=km_unknown)

    # thông số kỹ thuật: mặc định lấy cấu hình phổ biến nhất của mẫu xe trong dữ liệu
    specs = {}
    with st.expander('Thông số kỹ thuật (đã tự điền theo cấu hình phổ biến của mẫu xe)', expanded=False):
        s1, s2 = st.columns(2)
        for i, col in enumerate(NUM_SPECS):
            default = float(mode_or(same_model[col], mode_or(train[col], 0)))
            box = s1 if i % 2 == 0 else s2
            if col == 'Dung tích xi lanh (L)':
                specs[col] = box.number_input(col, 0.6, 8.0, default, step=0.1, format='%.1f', key=col + model_name)
            else:
                specs[col] = box.number_input(col, 2, 16, int(default), step=1, key=col + model_name)
        for i, col in enumerate(CAT_SPECS):
            options = list(train[col].value_counts().index)
            default = mode_or(same_model[col], options[0])
            box = s1 if (i + 1) % 2 == 0 else s2
            specs[col] = box.selectbox(col, options, index=options.index(default), key=col + model_name)

    with st.expander('Màu sắc và nơi bán (ảnh hưởng rất ít)', expanded=False):
        m1, m2, m3 = st.columns(3)
        colors_out = list(train['Màu ngoại thất'].value_counts().index)
        colors_in = list(train['Màu nội thất'].value_counts().index)
        provinces = list(train['Tỉnh'].value_counts().index)
        specs['Màu ngoại thất'] = m1.selectbox('Màu ngoại thất', colors_out)
        specs['Màu nội thất'] = m2.selectbox('Màu nội thất', colors_in)
        specs['Tỉnh'] = m3.selectbox('Tỉnh', provinces)

car = {'Hãng': brand, 'Mẫu xe': model_name, 'Năm sản xuất': int(year),
       'Số Km đã đi': np.nan if km_unknown else float(km), **specs}

with right:
    st.subheader('Kết quả dự đoán')
    price = float(predict(model, [car])[0])
    low, high = price * (1 - MAPE_TEST / 100), price * (1 + MAPE_TEST / 100)
    st.metric('Giá dự đoán', fmt_price(price))
    st.write('Khoảng tham khảo (± %s%%, sai số trung bình của mô hình): **%s – %s**' % (str(MAPE_TEST).replace('.', ','), fmt_price(low), fmt_price(high)))

    same_year = same_model[same_model['Năm sản xuất'] == year]
    n_model = len(same_model)
    if len(same_year):
        st.info('Dữ liệu có **%d tin** %s đời %d, giá rao trung vị **%s** (thấp nhất %s, cao nhất %s).' % (
            len(same_year), model_name, year, fmt_price(same_year[TARGET].median()),
            fmt_price(same_year[TARGET].min()), fmt_price(same_year[TARGET].max())))
    else:
        st.info('Dữ liệu không có tin nào %s đời %d. Mô hình dựa vào các đời khác của mẫu xe và các xe tương tự.' % (model_name, year))
    if n_model < 5:
        st.warning('Mẫu xe này chỉ có %d tin trong dữ liệu, mô hình gom vào nhóm "%s (hiếm)" nên kết quả kém chính xác hơn '
                   '(nhóm mẫu xe hiếm sai khoảng 24%%).' % (n_model, brand))

    # giá dự đoán theo năm sản xuất, giữ nguyên các thông tin khác
    years = list(range(max(year_min, year - 6), min(year_max, year + 4) + 1))
    by_year = pd.DataFrame({'Năm sản xuất': years,
                            'Giá dự đoán (triệu)': predict(model, [{**car, 'Năm sản xuất': y} for y in years]).round()})
    median_by_year = same_model.groupby('Năm sản xuất')[TARGET].median()
    by_year['Giá rao trung vị trong dữ liệu (triệu)'] = by_year['Năm sản xuất'].map(median_by_year)
    st.markdown('**Giá theo năm sản xuất** (giữ nguyên các thông tin khác)')
    long = by_year.melt('Năm sản xuất', var_name='Đường', value_name='Giá (triệu)').dropna()
    chart = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X('Năm sản xuất:O', title='Năm sản xuất', axis=alt.Axis(labelAngle=0)),
        y=alt.Y('Giá (triệu):Q', title='Giá (triệu đồng)'),
        color=alt.Color('Đường:N', title=None, legend=alt.Legend(orient='bottom', labelLimit=400)),
        tooltip=['Năm sản xuất', 'Đường', alt.Tooltip('Giá (triệu):Q', format=',.0f')],
    ).properties(height=280)
    st.altair_chart(chart)

    # một vài tin tương tự trong dữ liệu huấn luyện
    similar = same_model[(same_model['Năm sản xuất'] - year).abs() <= 1].copy()
    if len(similar):
        km_ref = 60_000 if km_unknown else km
        similar['_d'] = (similar['Số Km đã đi'].fillna(10**9) - km_ref).abs()  # tin không ghi km xếp cuối
        similar = similar.sort_values('_d').head(6)
        st.markdown('**Tin rao tương tự trong dữ liệu** (cùng mẫu xe, chênh tối đa 1 năm, số km gần nhất)')
        show = similar[['Năm sản xuất', 'Số Km đã đi', 'Hộp số', 'Tỉnh', TARGET]].rename(columns={TARGET: 'Giá rao (triệu)'})
        show['Số Km đã đi'] = show['Số Km đã đi'].map(lambda v: 'không ghi' if pd.isna(v) else format(int(v), ',').replace(',', '.'))
        st.dataframe(show, hide_index=True)

st.divider()
st.caption('Mô hình: %s. Kết quả chỉ mang tính tham khảo: giá thực tế còn phụ thuộc tình trạng xe, '
           'phiên bản và lịch sử bảo dưỡng, là những thông tin không có trong dữ liệu.' % model_source)
