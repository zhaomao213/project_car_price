"""Ứng dụng web dự đoán giá ô tô cũ (Streamlit), giao diện tối kiểu dashboard.

Chạy (mở Command Prompt ở thư mục codes):
    python -m streamlit run app.py

Màu nền tối và màu nhấn nằm trong codes/.streamlit/config.toml, nên cần chạy lệnh từ thư mục codes.

Ứng dụng dùng mô hình cuối của Bài kiểm tra 3: Voting (Extra Trees + Gradient Boosting đã tối ưu).
- Nếu đã có file ../models/voting_final.joblib (sinh ở mục 10 của 04_improvement.ipynb) thì đọc file đó.
- Nếu chưa có, ứng dụng tự huấn luyện lại mô hình từ ../data/train.csv với siêu tham số tốt nhất
  đã lưu trong ../data/bkt3_search_*.csv (khoảng 30–60 giây, chỉ một lần) rồi lưu file.
"""
import inspect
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

# xe mẫu cho nút "ví dụ nhanh": (nhãn nút, hãng, mẫu xe, năm sản xuất, số km)
EXAMPLES = [
    ('Toyota Vios 2019', 'Toyota', 'Toyota Vios', 2019, 60_000),
    ('Ford Ranger 2020', 'Ford', 'Ford Ranger', 2020, 80_000),
    ('Mazda CX5 2021', 'Mazda', 'Mazda CX5', 2021, 40_000),
    ('Mercedes C class 2019', 'Mercedes Benz', 'Mercedes Benz C class', 2019, 50_000),
]

# bảng màu tối, giống bộ slide bảo vệ
C_BG, C_CARD, C_LINE = '#0F1A30', '#1F2E50', '#2C3E66'
C_TEXT, C_MUTED, C_ACCENT, C_TEAL = '#E6ECF5', '#9FB0CB', '#F0A46E', '#5DCAA5'

st.set_page_config(page_title='Dự đoán giá ô tô cũ', page_icon='🚗', layout='wide')

st.markdown(f"""
<style>
.stApp {{ background: {C_BG}; }}
.block-container {{ padding-top: 3.5rem; max-width: 1400px; }}
.hdr {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap;
        border-bottom: 1px solid {C_LINE}; padding-bottom: 14px; margin-bottom: 18px; }}
.hdr h1 {{ font-size: 30px; margin: 0; padding: 0; color: {C_TEXT}; }}
.hdr .sub {{ color: {C_MUTED}; font-size: 14px; margin-top: 2px; }}
.badge {{ background: {C_CARD}; border: 1px solid {C_LINE}; border-radius: 999px; padding: 6px 14px;
          color: {C_TEXT}; font-size: 13px; }}
.badge .dot {{ color: {C_TEAL}; }}
.kpi {{ background: {C_CARD}; border: 1px solid {C_LINE}; border-radius: 12px; padding: 14px 18px; height: 100%; margin-bottom: 14px; }}
.kpi .lbl {{ color: {C_MUTED}; font-size: 12px; letter-spacing: .6px; text-transform: uppercase; }}
.kpi .val {{ color: {C_TEXT}; font-size: 28px; font-weight: 700; line-height: 1.2; margin-top: 4px; }}
.kpi.hot {{ border-color: {C_ACCENT}; }}
.kpi.hot .val {{ color: {C_ACCENT}; font-size: 34px; }}
.kpi .note {{ color: {C_MUTED}; font-size: 13px; margin-top: 2px; }}
.sec {{ color: {C_MUTED}; font-size: 12px; letter-spacing: .6px; text-transform: uppercase; margin: 6px 0 6px; }}
.flow {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; color: {C_MUTED}; }}
.chip {{ background: {C_CARD}; border: 1px solid {C_LINE}; border-radius: 8px; padding: 8px 12px; color: {C_TEXT}; font-size: 14px; }}
.chip.hot {{ border-color: {C_ACCENT}; color: {C_ACCENT}; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background: {C_CARD}; border-color: {C_LINE} !important; }}
</style>
""", unsafe_allow_html=True)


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
        return single_thread(joblib.load(MODEL_PATH)), 'đọc từ file ' + MODEL_PATH.name
    train = load_train()
    model = build_final_model().fit(train[FEATURES], np.log1p(train[TARGET]))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    return single_thread(model), 'vừa huấn luyện từ train.csv và lưu vào ' + MODEL_PATH.name


def single_thread(model):
    # dự đoán vài dòng thì không cần chạy song song; tắt n_jobs để tránh bị treo luồng trên Windows
    for est in [model] + [e for _, e in getattr(model, 'named_estimators_', {}).items()]:
        for step in getattr(est, 'named_steps', {}).values():
            if hasattr(step, 'n_jobs'):
                step.n_jobs = 1
    return model


def predict(model, rows):
    X = pd.DataFrame(rows).reindex(columns=FEATURES)
    return np.expm1(model.predict(X))  # mô hình học trên log(1 + giá)


def fmt_price(trieu):
    # 473 -> "473 triệu", 1234 -> "1,23 tỷ"
    if trieu >= 1000:
        return ('%.2f tỷ' % (trieu / 1000)).replace('.', ',')
    return '{:,.0f} triệu'.format(trieu).replace(',', '.')


def fmt_int(n):
    return format(int(n), ',').replace(',', '.')


def stretch(func):
    # bản Streamlit mới dùng width='stretch', bản cũ dùng use_container_width=True
    return {'width': 'stretch'} if 'width' in inspect.signature(func).parameters else {'use_container_width': True}


def vn(x, digits=1):
    # 304.5 -> "304,5"; -0.009 -> "−0,009"
    s = ('{:,.%df}' % digits).format(abs(x)).replace(',', ' ').replace('.', ',').replace(' ', '.')
    return ('−' if x < 0 else '') + s


def mode_or(series, default):
    s = series.dropna()
    return s.mode().iloc[0] if len(s) else default


def kpi(label, value, note='', hot=False):
    # một ô số liệu kiểu dashboard
    cls = 'kpi hot' if hot else 'kpi'
    note_html = f'<div class="note">{note}</div>' if note else ''
    return f'<div class="{cls}"><div class="lbl">{label}</div><div class="val">{value}</div>{note_html}</div>'


def dark_chart(chart):
    # chữ và lưới của biểu đồ Altair hợp với nền tối
    return (chart.configure(background='transparent')
            .configure_axis(labelColor=C_MUTED, titleColor=C_MUTED, gridColor=C_LINE, domainColor=C_LINE, tickColor=C_LINE)
            .configure_legend(labelColor=C_TEXT, titleColor=C_MUTED)
            .configure_view(stroke=None))


def use_example(brand, model_name, year, km):
    # nút ví dụ nhanh: điền sẵn thông tin xe (chạy trước khi các ô nhập được vẽ lại)
    st.session_state['brand'] = brand
    st.session_state['model_name'] = model_name
    st.session_state['year'] = year
    st.session_state['km'] = km
    st.session_state['km_unknown'] = False


# ---------------------------------------------------------------- giao diện
train = load_train()
with st.spinner('Đang tải mô hình (lần đầu có thể mất 30–60 giây)...'):
    model, model_source = load_model()

st.markdown(f"""
<div class="hdr">
  <div><h1>🚗 Dự đoán giá ô tô cũ</h1>
  <div class="sub">Nhóm 12 · Học phần Học máy · Trường ĐH Công nghệ Thông tin và Truyền thông</div></div>
  <div class="badge"><span class="dot">●</span> Mô hình Voting · học từ {fmt_int(len(train))} tin rao</div>
</div>
""", unsafe_allow_html=True)

tab_predict, tab_model = st.tabs(['Dự đoán giá', 'Về mô hình'])

with tab_predict:
    st.markdown('<div class="sec">Ví dụ nhanh</div>', unsafe_allow_html=True)
    ex_cols = st.columns(len(EXAMPLES))
    for col, (label, b, m, y, k) in zip(ex_cols, EXAMPLES):
        col.button(label, on_click=use_example, args=(b, m, y, k), **stretch(st.button))

    left, right = st.columns([1, 1.7], gap='large')

    with left:
        with st.container(border=True):
            st.markdown('<div class="sec">Thông tin xe</div>', unsafe_allow_html=True)
            brands = list(train['Hãng'].value_counts().index)
            if st.session_state.get('brand') not in brands:
                st.session_state['brand'] = 'Toyota' if 'Toyota' in brands else brands[0]
            brand = st.selectbox('Hãng', brands, key='brand')

            models_of_brand = list(train.loc[train['Hãng'] == brand, 'Mẫu xe'].value_counts().index)
            if st.session_state.get('model_name') not in models_of_brand:
                st.session_state['model_name'] = models_of_brand[0]
            model_name = st.selectbox('Mẫu xe', models_of_brand, key='model_name',
                                      help='Danh sách xếp theo số tin rao, mẫu xe phổ biến ở trên')
            same_model = train[train['Mẫu xe'] == model_name]

            year_min, year_max = int(train['Năm sản xuất'].min()), int(train['Năm sản xuất'].max())
            if 'year' not in st.session_state:
                st.session_state['year'] = 2019
            if 'km' not in st.session_state:
                st.session_state['km'] = 60_000
            c1, c2 = st.columns(2)
            year = c1.number_input('Năm sản xuất', year_min, year_max, step=1, key='year')
            km = c2.number_input('Số km đã đi', 0, 1_000_000, step=5_000, key='km',
                                 disabled=st.session_state.get('km_unknown', False))
            km_unknown = st.checkbox('Không rõ số km', key='km_unknown')

            # thông số kỹ thuật: mặc định lấy cấu hình phổ biến nhất của mẫu xe trong dữ liệu
            specs = {}
            with st.expander('Thông số kỹ thuật (tự điền theo cấu hình phổ biến của mẫu xe)', expanded=False):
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
                colors_out = list(train['Màu ngoại thất'].value_counts().index)
                colors_in = list(train['Màu nội thất'].value_counts().index)
                provinces = list(train['Tỉnh'].value_counts().index)
                specs['Màu ngoại thất'] = st.selectbox('Màu ngoại thất', colors_out)
                specs['Màu nội thất'] = st.selectbox('Màu nội thất', colors_in)
                specs['Tỉnh'] = st.selectbox('Tỉnh', provinces)

    car = {'Hãng': brand, 'Mẫu xe': model_name, 'Năm sản xuất': int(year),
           'Số Km đã đi': np.nan if km_unknown else float(km), **specs}

    with right:
        price = float(predict(model, [car])[0])
        low, high = price * (1 - MAPE_TEST / 100), price * (1 + MAPE_TEST / 100)
        same_year = same_model[same_model['Năm sản xuất'] == year]
        n_model = len(same_model)

        k1, k2, k3 = st.columns([1.25, 1, 1])
        k1.markdown(kpi('Giá dự đoán', fmt_price(price), '%s đời %d' % (model_name, year), hot=True), unsafe_allow_html=True)
        k2.markdown(kpi('Khoảng tham khảo', '±%s%%' % str(MAPE_TEST).replace('.', ','),
                        '%s – %s' % (fmt_price(low), fmt_price(high))), unsafe_allow_html=True)
        if len(same_year):
            k3.markdown(kpi('Tin cùng mẫu, cùng đời', '%d tin' % len(same_year),
                            'giá rao trung vị %s' % fmt_price(same_year[TARGET].median())), unsafe_allow_html=True)
        else:
            k3.markdown(kpi('Tin cùng mẫu, cùng đời', '0 tin', 'mô hình dựa vào các đời khác'), unsafe_allow_html=True)

        if n_model < 5:
            st.warning('Mẫu xe này chỉ có %d tin trong dữ liệu, mô hình gom vào nhóm "%s (hiếm)" nên kết quả kém chính xác hơn '
                       '(nhóm mẫu xe hiếm sai khoảng 24%%).' % (n_model, brand))

        # giá dự đoán theo năm sản xuất, giữ nguyên các thông tin khác
        with st.container(border=True):
            st.markdown('<div class="sec">Giá theo năm sản xuất (giữ nguyên các thông tin khác)</div>', unsafe_allow_html=True)
            years = list(range(max(year_min, year - 6), min(year_max, year + 4) + 1))
            by_year = pd.DataFrame({'Năm sản xuất': years,
                                    'Giá dự đoán (triệu)': predict(model, [{**car, 'Năm sản xuất': y} for y in years]).round()})
            median_by_year = same_model.groupby('Năm sản xuất')[TARGET].median()
            by_year['Giá rao trung vị trong dữ liệu (triệu)'] = by_year['Năm sản xuất'].map(median_by_year)
            long = by_year.melt('Năm sản xuất', var_name='Đường', value_name='Giá (triệu)').dropna()
            chart = alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X('Năm sản xuất:O', title='Năm sản xuất', axis=alt.Axis(labelAngle=0)),
                y=alt.Y('Giá (triệu):Q', title='Giá (triệu đồng)', scale=alt.Scale(zero=False)),
                color=alt.Color('Đường:N', title=None,
                                scale=alt.Scale(domain=['Giá dự đoán (triệu)', 'Giá rao trung vị trong dữ liệu (triệu)'],
                                                range=[C_ACCENT, C_TEAL]),
                                legend=alt.Legend(orient='bottom', labelLimit=400)),
                tooltip=['Năm sản xuất', 'Đường', alt.Tooltip('Giá (triệu):Q', format=',.0f')],
            ).properties(height=260)
            st.altair_chart(dark_chart(chart), **stretch(st.altair_chart))

        # một vài tin tương tự trong dữ liệu huấn luyện
        similar = same_model[(same_model['Năm sản xuất'] - year).abs() <= 1].copy()
        if len(similar):
            km_ref = 60_000 if km_unknown else km
            similar['_d'] = (similar['Số Km đã đi'].fillna(10**9) - km_ref).abs()  # tin không ghi km xếp cuối
            similar = similar.sort_values('_d').head(6)
            st.markdown('<div class="sec">Tin rao tương tự trong dữ liệu (cùng mẫu xe, chênh tối đa 1 năm, số km gần nhất)</div>',
                        unsafe_allow_html=True)
            show = similar[['Năm sản xuất', 'Số Km đã đi', 'Hộp số', 'Tỉnh', TARGET]].rename(columns={TARGET: 'Giá rao (triệu)'})
            show['Số Km đã đi'] = show['Số Km đã đi'].map(lambda v: 'không ghi' if pd.isna(v) else fmt_int(v))
            st.dataframe(show, hide_index=True, **stretch(st.dataframe))

with tab_model:
    # số liệu lấy từ báo cáo (Bài kiểm tra 3, tập kiểm tra 4.652 tin)
    st.markdown('<div class="sec">Kết quả mô hình cuối trên tập kiểm tra (4.652 tin)</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi('MAPE', '8,4%', 'sai số tương đối trung bình', hot=True), unsafe_allow_html=True)
    m2.markdown(kpi('MAE', '83,8 triệu', 'sai số tuyệt đối trung bình'), unsafe_allow_html=True)
    m3.markdown(kpi('R² (log giá)', '0,975', 'mục tiêu đề tài ≥ 0,85'), unsafe_allow_html=True)
    m4.markdown(kpi('RMSE', '304,5 triệu', 'giảm 23% so với Random Forest'), unsafe_allow_html=True)

    st.markdown('<div class="sec" style="margin-top:18px">So sánh trên tập kiểm tra</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({
        'Mô hình': ['Baseline: đoán giá trung vị', 'Random Forest (Bài kiểm tra 2)', 'Voting (mô hình cuối)'],
        'RMSE (triệu)': ['1.888', '397', '304,5'],
        'MAE (triệu)': ['697', '96', '83,8'],
        'R² log giá': [vn(-0.009, 3), vn(0.967, 3), vn(0.975, 3)],
        'MAPE': ['79,5%', '9,5%', '8,4%'],
    }), hide_index=True, **stretch(st.dataframe))

    st.markdown('<div class="sec" style="margin-top:18px">Quy trình</div>', unsafe_allow_html=True)
    st.markdown("""
<div class="flow">
<span class="chip">Tin rao (15 đặc trưng)</span>→
<span class="chip">Điền khuyết</span>→
<span class="chip">Đặc trưng mới, gộp mẫu xe hiếm</span>→
<span class="chip">Mã hóa tần suất + mục tiêu</span>→
<span class="chip">Extra Trees + Gradient Boosting</span>→
<span class="chip hot">Voting: trung bình hai mô hình</span>
</div>
""", unsafe_allow_html=True)
    st.markdown('')
    st.markdown('- Mô hình học trên log(1 + giá), dự đoán xong đổi ngược về triệu đồng.\n'
                '- Siêu tham số chọn bằng kiểm định chéo 5-fold trên tập huấn luyện, tập kiểm tra chỉ dùng một lần.\n'
                '- Sai số còn lớn ở xe giá rất cao và mẫu xe có dưới 5 tin rao (sai trung vị khoảng 24%).')

st.divider()
st.caption('Mô hình: %s. Kết quả chỉ mang tính tham khảo: giá thực tế còn phụ thuộc tình trạng xe, '
           'phiên bản và lịch sử bảo dưỡng, là những thông tin không có trong dữ liệu.' % model_source)
