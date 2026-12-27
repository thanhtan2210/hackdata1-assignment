"""Dashboard chất lượng nước – HackData 1 (Nhóm 14).

Chạy:  .venv\\Scripts\\python.exe dashboard\\app.py   → mở http://127.0.0.1:8060
Dữ liệu: output/results.pkl (notebook chính, mục 4.4) và output/spark_benchmark.csv (notebook benchmark).
"""
import os, pickle
import numpy as np, pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, dash_table, Input, Output, State, ctx, no_update

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = pickle.load(open(os.path.join(ROOT, 'output', 'results.pkl'), 'rb'))
BENCH = pd.read_csv(os.path.join(ROOT, 'output', 'spark_benchmark.csv'))

pdf = R['pdf'].copy(); pdf['week'] = pd.to_datetime(pdf['week']); pdf['year'] = pdf.week.dt.year; pdf['month'] = pdf.week.dt.month
pdf['name'] = pdf['name'].fillna('').str.strip().str.title()
SITES = pdf.groupby('site').agg(name=('name', 'first'), lat=('lat', 'first'), lon=('lon', 'first')).reset_index()
SITES['label'] = SITES.site.astype(str) + ' · ' + SITES.name
TREND = R['trend'][['site', 'slope_WQI', 'r2']]
res, preds, cv, win_df, best_model = R['res'], R['preds'], R['cv'], R['win_df'], R['best_model']
INDS = ['pH', 'DO', 'NH4N', 'CODMn']
UNITS = {'pH': '', 'DO': 'mg/l', 'NH4N': 'mg/l', 'CODMn': 'mg/l', 'WQI': 'điểm'}
TARGETS = ['WQI', 'pH', 'CODMn']
MODELS = ['Persistence', 'RF (Spark)', 'GBT (Spark)', 'XGBoost', 'LSTM', 'GRU', 'BiLSTM']
Y0, Y1 = int(pdf.year.min()), int(pdf.year.max())

# ---- Màu: hạng WQI = thang phân cực (xanh = đạt, đỏ = không đạt), mỗi nhánh 3 bậc một sắc độ (đã kiểm tra bằng validator)
CLASSES = ['1-Rất tốt', '2-Tốt', '3-Trung bình', '4-Kém', '5-Ô nhiễm nặng', '6-Rất nặng']
CLASS_COLOR = dict(zip(CLASSES, ['#0e3d7e', '#2370cd', '#84b9f3', '#f08a80', '#d43a32', '#8a1414']))
CLASS_LABEL = {c: c[2:] for c in CLASSES}
def wqi_class(v):
    return CLASSES[0 if v >= 91 else 1 if v >= 76 else 2 if v >= 51 else 3 if v >= 26 else 4 if v >= 10 else 5]

THEMES = {
    'light': dict(surface='#ffffff', page='#f5f6f8', text='#191919', text2='#666666', grid='#ececec', axis='#bdbdbd',
                  s1='#257de0', s2='#f47230', s3='#00b894', neutral='#9e9e9e', ink='#191919', map='carto-positron'),
    'dark':  dict(surface='#1f1f1f', page='#141414', text='#efefef', text2='#9c9c9c', grid='#2e2e2e', axis='#555555',
                  s1='#338ced', s2='#e76624', s3='#00a888', neutral='#7a7a7a', ink='#efefef', map='carto-darkmatter'),
}

def style(fig, t, h=320, legend=True):
    T = THEMES[t]
    fig.update_layout(height=h, margin=dict(l=48, r=16, t=36, b=36), paper_bgcolor=T['surface'], plot_bgcolor=T['surface'],
                      font=dict(family='Inter, Segoe UI, Arial', size=12, color=T['text']), title_font=dict(size=13, color=T['text']),
                      hoverlabel=dict(bgcolor=T['surface'], font_color=T['text'], bordercolor=T['axis']),
                      showlegend=legend, legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0, font=dict(color=T['text2'], size=11)))
    fig.update_xaxes(gridcolor=T['grid'], linecolor=T['axis'], zeroline=False, tickfont=dict(color=T['text2']))
    fig.update_yaxes(gridcolor=T['grid'], linecolor=T['axis'], zeroline=False, tickfont=dict(color=T['text2']))
    return fig

def gapify(d, x='week', max_gap_days=35):
    # chèn NaN ở chỗ đứt quãng dài để đường không nối thẳng qua khoảng trống dữ liệu
    d = d.copy(); d[x] = pd.to_datetime(d[x]); d = d.sort_values(x)
    if len(d) < 2: return d
    xs = d[x]; gap = xs.diff().dt.days > max_gap_days
    if not gap.any(): return d
    brk = d[gap].copy(); brk[x] = xs[gap] - pd.Timedelta(days=1)
    for c in brk.columns:
        if c != x and pd.api.types.is_numeric_dtype(brk[c]): brk[c] = np.nan
    return pd.concat([d, brk]).sort_values(x)

def filt(yr):
    return pdf[(pdf.year >= yr[0]) & (pdf.year <= yr[1])]

# ======================================================================= layout
def card(title, body, sub=None, cls=''):
    return html.Div([html.Div([html.H3(title), html.Span(sub, className='sub') if sub else None], className='card-head'), body],
                    className=f'card {cls}')

def kpi(id_, label):
    return html.Div([html.Div(label, className='kpi-label'), html.Div(id=id_, className='kpi-value'),
                     html.Div(id=id_ + '-sub', className='kpi-sub')], className='kpi')

controls = html.Div([
    html.Div([html.Label('Trạm quan trắc'),
              dcc.Dropdown(SITES.sort_values('site').apply(lambda r: {'label': r.label, 'value': int(r.site)}, axis=1).tolist(),
                           value=19, id='site', clearable=False)], className='ctl ctl-site'),
    html.Div([html.Label('Chỉ số'), dcc.RadioItems(['WQI'] + INDS, 'WQI', id='ind', inline=True, className='seg')], className='ctl'),
    html.Div([html.Label(f'Giai đoạn'), dcc.RangeSlider(Y0, Y1, 1, value=[Y0, Y1], id='yr',
              marks={y: str(y) if y in (Y0, Y1) or y % 2 == 0 else '' for y in range(Y0, Y1 + 1)},
              tooltip={'placement': 'bottom'})], className='ctl ctl-yr'),
], className='controls')

legend_classes = html.Div([html.Span([html.I(style={'background': CLASS_COLOR[c]}), CLASS_LABEL[c]], className='lg')
                           for c in CLASSES], className='class-legend')

tab_overview = html.Div([
    html.Div([kpi('k-sites', 'Trạm quan trắc'), kpi('k-wqi', 'WQI trung bình'), kpi('k-good', 'Tỷ lệ đạt (WQI ≥ 76)'),
              kpi('k-bad', 'Tỷ lệ kém (WQI < 51)'), kpi('k-trend', 'Trạm đang cải thiện')], className='kpis'),
    html.Div([
        card('Bản đồ chất lượng nước', html.Div([dcc.Graph(id='map', config={'displayModeBar': False}), legend_classes]),
             'WQI trung bình theo trạm · click một trạm để chọn', 'span-7'),
        card('Thông số gây ô nhiễm', dcc.Graph(id='limit', config={'displayModeBar': False}),
             'Thông số có điểm thấp nhất khi WQI < 51', 'span-5'),
    ], className='grid'),
    html.Div([
        card('Diễn biến theo thời gian', dcc.Graph(id='trend', config={'displayModeBar': False}), 'Trung bình theo năm', 'span-6'),
        card('Cơ cấu hạng WQI', dcc.Graph(id='classes', config={'displayModeBar': False}), '% số tuần quan trắc theo năm', 'span-6'),
    ], className='grid'),
])

tab_site = html.Div([
    html.Div(id='site-header', className='site-header'),
    html.Div([card('Chuỗi thời gian 4 thông số', dcc.Graph(id='site-ts', config={'displayModeBar': False}),
                   'Trạm đang chọn (màu) so với trung bình mạng lưới (xám)', 'span-12')], className='grid'),
    html.Div([
        card('Tính mùa vụ', dcc.Graph(id='season', config={'displayModeBar': False}), 'Trung bình ± độ lệch chuẩn theo tháng', 'span-6'),
        card('Phân bố hạng của trạm', dcc.Graph(id='site-cls', config={'displayModeBar': False}), 'Số tuần theo hạng WQI', 'span-6'),
    ], className='grid'),
])

tab_compare = html.Div([
    html.Div([
        card('Xếp hạng trạm', dcc.Graph(id='rank', config={'displayModeBar': False}), '12 trạm kém nhất và 12 trạm tốt nhất theo chỉ số đang chọn', 'span-7'),
        card('Xu hướng WQI theo trạm', dcc.Graph(id='slope', config={'displayModeBar': False}), 'Độ dốc hồi quy (điểm/năm), 2007–2018', 'span-5'),
    ], className='grid'),
    html.Div([card('Ma trận năm × tháng', dcc.Graph(id='heat', config={'displayModeBar': False}), 'Trung bình toàn mạng lưới', 'span-12')], className='grid'),
])

tab_model = html.Div([
    html.Div([html.Div([html.Label('Chỉ số dự báo'), dcc.RadioItems(TARGETS, 'WQI', id='target', inline=True, className='seg')], className='ctl'),
              html.Div([html.Label('So sánh mô hình'), dcc.Dropdown(MODELS[1:], ['XGBoost', 'GRU'], id='models', multi=True)], className='ctl ctl-site')],
             className='controls inner'),
    html.Div([
        card('Sai số trên tập test', dcc.Graph(id='rmse', config={'displayModeBar': False}), 'RMSE · thấp hơn là tốt hơn · xám = baseline Persistence', 'span-5'),
        card('Actual vs Predicted', dcc.Graph(id='avp', config={'displayModeBar': False}), 'Tập test (05/2016 – 12/2018) tại trạm đang chọn', 'span-7'),
    ], className='grid'),
    html.Div([
        card('Bảng kết quả', html.Div(id='mtable'), 'MAE · RMSE · R² · % giảm RMSE so với Persistence', 'span-7'),
        card('Độ khớp tổng thể', dcc.Graph(id='scatter', config={'displayModeBar': False}), 'Mô hình tốt nhất · đường chéo y = x', 'span-5'),
    ], className='grid'),
])

tab_spark = html.Div([
    html.Div([
        card('Tối ưu cấu hình Spark', dcc.Graph(id='bench', config={'displayModeBar': False}), 'Thời gian chạy pipeline ETL (giây, lần chạy thứ 2)', 'span-7'),
        card('Kích thước cửa sổ trượt (LSTM)', dcc.Graph(id='win', config={'displayModeBar': False}), 'RMSE trên tập validation', 'span-5'),
    ], className='grid'),
    html.Div([card('Cross-validation theo thời gian (XGBoost)', dcc.Graph(id='cv', config={'displayModeBar': False}),
                   'R² trên 4 fold expanding-window', 'span-12')], className='grid'),
])

app = Dash(__name__, title='Chất lượng nước · HackData 1', assets_folder=os.path.join(os.path.dirname(__file__), 'assets'))
app.layout = html.Div([
    dcc.Store(id='theme', data='light'),
    dcc.Location(id='url'),
    html.Header([
        html.Div([html.H1('Chất lượng nước sông Trung Quốc'),
                  html.P(f'149 trạm · {len(pdf):,} tuần quan trắc · {Y0}–{Y1} · WQI theo cấu trúc VN_WQI (QĐ 1460)'.replace(',', '.'))]),
        html.Div([html.Span('HackData 1 · Nhóm 14 · Phan Thanh Tấn', className='who'),
                  html.Button('◐ Giao diện tối', id='theme-btn', className='theme-btn')], className='hdr-right'),
    ], className='hdr'),
    controls,
    dcc.Tabs(id='tabs', value='overview', className='tabs', children=[
        dcc.Tab(label='Tổng quan', value='overview', children=tab_overview, className='tab', selected_className='tab-on'),
        dcc.Tab(label='Chi tiết trạm', value='site', children=tab_site, className='tab', selected_className='tab-on'),
        dcc.Tab(label='So sánh', value='compare', children=tab_compare, className='tab', selected_className='tab-on'),
        dcc.Tab(label='Mô hình dự báo', value='model', children=tab_model, className='tab', selected_className='tab-on'),
        dcc.Tab(label='Spark & kiểm chứng', value='spark', children=tab_spark, className='tab', selected_className='tab-on'),
    ]),
    html.Footer('Nguồn: China Water Quality Monitoring (CNEMC) · Xử lý bằng PySpark · Dự báo: Spark MLlib, XGBoost, LSTM/GRU/BiLSTM'),
], id='root', className='root light')

# ======================================================================= callbacks
@app.callback(Output('theme', 'data'), Output('root', 'className'), Output('theme-btn', 'children'),
              Input('theme-btn', 'n_clicks'), Input('url', 'search'), State('theme', 'data'))
def toggle(_, q, t):
    if ctx.triggered_id == 'theme-btn':
        t = 'dark' if t == 'light' else 'light'
    else:                                   # ?theme=dark trên URL
        t = 'dark' if 'theme=dark' in (q or '') else 'light'
    return t, f'root {t}', '◐ Giao diện sáng' if t == 'dark' else '◐ Giao diện tối'

@app.callback(Output('tabs', 'value'), Input('url', 'search'))
def tab_from_url(q):
    # cho phép mở thẳng một tab: http://127.0.0.1:8060/?tab=model
    from urllib.parse import parse_qs
    v = parse_qs((q or '').lstrip('?')).get('tab', [None])[0]
    return v if v in ('overview', 'site', 'compare', 'model', 'spark') else no_update

@app.callback(Output('site', 'value'), Input('map', 'clickData'), prevent_initial_call=True)
def pick(cd):
    return int(cd['points'][0]['customdata'][0]) if cd else no_update

@app.callback([Output(f'k-{k}', 'children') for k in ('sites', 'wqi', 'good', 'bad', 'trend')] +
              [Output(f'k-{k}-sub', 'children') for k in ('sites', 'wqi', 'good', 'bad', 'trend')],
              Input('yr', 'value'))
def kpis(yr):
    d = filt(yr)
    first, last = d[d.year == d.year.min()].WQI.mean(), d[d.year == d.year.max()].WQI.mean()
    imp = int((TREND.slope_WQI > 0).sum())
    return (f'{d.site.nunique()}', f'{d.WQI.mean():.1f}', f'{(d.WQI >= 76).mean() * 100:.1f}%', f'{(d.WQI < 51).mean() * 100:.1f}%',
            f'{imp}/{len(TREND)}',
            f'{len(d):,} tuần dữ liệu'.replace(',', '.'), f'{yr[0]}: {first:.1f} → {yr[1]}: {last:.1f}',
            'Hạng Rất tốt + Tốt', 'Kém, Ô nhiễm nặng, Rất nặng', 'Độ dốc WQI dương 2007–2018')

@app.callback(Output('map', 'figure'), Input('yr', 'value'), Input('ind', 'value'), Input('site', 'value'), Input('theme', 'data'))
def fig_map(yr, ind, site, t):
    T = THEMES[t]
    a = filt(yr).groupby('site').agg(WQI=('WQI', 'mean'), v=(ind, 'mean'), n=('WQI', 'size')).reset_index().merge(SITES, on='site')
    a['cls'] = a.WQI.apply(wqi_class)
    land = '#f3f4f6' if t == 'light' else '#262626'
    fig = go.Figure()
    for c in CLASSES:
        g = a[a.cls == c]
        fig.add_trace(go.Scattergeo(lat=g.lat, lon=g.lon, mode='markers', name=CLASS_LABEL[c], customdata=g[['site', 'name', 'WQI', 'v', 'n']],
            marker=dict(size=10, color=CLASS_COLOR[c], line=dict(color=T['surface'] if t == 'light' else '#d0d0d0', width=1.5 if t == 'light' else 1)),
            hovertemplate='<b>%{customdata[1]}</b> (trạm %{customdata[0]})<br>WQI TB: %{customdata[2]:.1f}<br>'
                          f'{ind} TB: ' + '%{customdata[3]:.2f}<br>%{customdata[4]} tuần<extra></extra>'))
    s = a[a.site == site]
    fig.add_trace(go.Scattergeo(lat=s.lat, lon=s.lon, mode='markers+text', text=[f'Trạm {site}'] * len(s), textposition='top center',
                                textfont=dict(color=T['text'], size=12), marker=dict(size=20, color='rgba(0,0,0,0)', line=dict(color=T['ink'], width=2)),
                                hoverinfo='skip', showlegend=False))
    fig.update_geos(projection_type='mercator', lataxis_range=[17, 54], lonaxis_range=[73, 136], showland=True, landcolor=land,
                    showcountries=True, countrycolor=T['axis'], showcoastlines=True, coastlinecolor=T['axis'], showocean=True,
                    oceancolor=T['surface'], showlakes=True, lakecolor=T['surface'], showrivers=True, rivercolor='#9dc8f7' if t == 'light' else '#2b4a6e',
                    bgcolor=T['surface'], resolution=50, showframe=False)
    style(fig, t, 420, legend=False).update_layout(margin=dict(l=0, r=0, t=0, b=0))
    return fig

@app.callback(Output('limit', 'figure'), Input('yr', 'value'), Input('theme', 'data'))
def fig_limit(yr, t):
    T = THEMES[t]
    d = filt(yr); d = d[d.WQI < 51]
    # điểm phụ q không có trong pdf → tính lại thông số giới hạn từ ngưỡng (khớp công thức notebook)
    def q(v, xs, qs, lo, hi):
        return np.interp(v, xs, qs, left=lo, right=hi)
    qp = np.where((d.pH < 5.5) | (d.pH > 9), 10, np.interp(d.pH, [5.5, 6, 8.5, 9], [50, 100, 100, 50]))
    qs = pd.DataFrame({'pH': qp, 'DO': q(d.DO, [2, 3, 5, 6, 7.5], [10, 25, 50, 75, 100], 1, 100),
                       'CODMn': q(d.CODMn, [2, 4, 6, 10, 15], [100, 75, 50, 25, 10], 100, 1),
                       'NH4N': q(d.NH4N, [0.15, 0.5, 1, 1.5, 2], [100, 75, 50, 25, 10], 100, 1)})
    lim = qs.idxmin(axis=1).value_counts(normalize=True).reindex(['pH', 'CODMn', 'DO', 'NH4N']).fillna(0) * 100
    names = {'pH': 'pH', 'CODMn': 'CODMn (hữu cơ)', 'DO': 'DO (oxy hòa tan)', 'NH4N': 'NH₄-N (amoni)'}
    fig = go.Figure(go.Bar(x=lim.values, y=[names[i] for i in lim.index], orientation='h', marker=dict(color=T['s1'], cornerradius=4),
                           text=[f'{v:.1f}%' for v in lim.values], textposition='outside', textfont=dict(color=T['text']),
                           hovertemplate='%{y}: %{x:.1f}% số tuần WQI < 51<extra></extra>'))
    fig.update_xaxes(range=[0, lim.max() * 1.25], ticksuffix='%')
    return style(fig, t, 420, legend=False).update_layout(bargap=0.45, margin=dict(l=120))

@app.callback(Output('trend', 'figure'), Input('yr', 'value'), Input('ind', 'value'), Input('site', 'value'), Input('theme', 'data'))
def fig_trend(yr, ind, site, t):
    T = THEMES[t]; d = filt(yr)
    nat = d.groupby('year')[ind].mean(); s = d[d.site == site].groupby('year')[ind].mean()
    q25, q75 = d.groupby('year')[ind].quantile(.25), d.groupby('year')[ind].quantile(.75)
    fig = go.Figure([
        go.Scatter(x=list(q25.index) + list(q75.index[::-1]), y=list(q25.values) + list(q75.values[::-1]), fill='toself',
                   fillcolor='rgba(158,158,158,0.18)', line=dict(width=0), name='Khoảng P25–P75', hoverinfo='skip'),
        go.Scatter(x=nat.index, y=nat.values, name='Trung bình mạng lưới', mode='lines+markers', line=dict(color=T['neutral'], width=2),
                   marker=dict(size=8), hovertemplate='%{x}: %{y:.2f}<extra>Mạng lưới</extra>'),
        go.Scatter(x=s.index, y=s.values, name=f'Trạm {site}', mode='lines+markers', line=dict(color=T['s1'], width=2),
                   marker=dict(size=8), hovertemplate='%{x}: %{y:.2f}<extra>Trạm ' + str(site) + '</extra>'),
    ])
    fig.update_yaxes(title_text=f'{ind} ({UNITS[ind]})' if UNITS[ind] else ind)
    return style(fig, t, 320).update_layout(hovermode='x unified')

@app.callback(Output('classes', 'figure'), Input('yr', 'value'), Input('theme', 'data'))
def fig_classes(yr, t):
    T = THEMES[t]; d = filt(yr)
    c = d.groupby(['year', 'WQI_class']).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    c = c.div(c.sum(axis=1), axis=0) * 100
    fig = go.Figure([go.Bar(x=c.index, y=c[k], name=CLASS_LABEL[k], marker=dict(color=CLASS_COLOR[k], line=dict(color=T['surface'], width=1)),
                            hovertemplate='%{x} · ' + CLASS_LABEL[k] + ': %{y:.1f}%<extra></extra>') for k in CLASSES])
    fig.update_yaxes(ticksuffix='%', range=[0, 100])
    return style(fig, t, 320).update_layout(barmode='stack', bargap=0.25, legend_traceorder='normal')

@app.callback(Output('site-header', 'children'), Input('site', 'value'), Input('yr', 'value'))
def site_header(site, yr):
    d = filt(yr); s = d[d.site == site]; info = SITES[SITES.site == site].iloc[0]
    tr = TREND[TREND.site == site]
    slope = f'{tr.slope_WQI.iloc[0]:+.2f} điểm/năm' if len(tr) else '–'
    if not len(s):
        return html.Div('Không có dữ liệu trong giai đoạn đã chọn.', className='empty')
    cls = wqi_class(s.WQI.mean())
    rank = int(d.groupby('site').WQI.mean().rank(ascending=False)[site])
    chip = lambda lbl, val: html.Div([html.Span(lbl), html.B(val)], className='chip')
    return [html.Div([html.H2(f'{info["name"]}'), html.Span(f'Trạm {site} · {info.lat:.2f}°N, {info.lon:.2f}°E', className='sub')]),
            html.Div([html.Span([html.I(style={'background': CLASS_COLOR[cls]}), CLASS_LABEL[cls]], className='badge'),
                      chip('WQI TB', f'{s.WQI.mean():.1f}'), chip('Xếp hạng', f'{rank}/{d.site.nunique()}'),
                      chip('Xu hướng', slope), chip('Số tuần', f'{len(s)}'),
                      chip('pH', f'{s.pH.mean():.2f}'), chip('DO', f'{s.DO.mean():.2f}'),
                      chip('NH₄-N', f'{s.NH4N.mean():.2f}'), chip('CODMn', f'{s.CODMn.mean():.2f}')], className='chips')]

@app.callback(Output('site-ts', 'figure'), Input('site', 'value'), Input('yr', 'value'), Input('theme', 'data'))
def fig_site_ts(site, yr, t):
    T = THEMES[t]; d = filt(yr); s = gapify(d[d.site == site][['week'] + INDS])
    nat = d.groupby('week')[INDS].mean().rolling(4, min_periods=1).mean()
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.12, horizontal_spacing=0.07,
                        subplot_titles=[f'{i} ({UNITS[i]})' if UNITS[i] else i for i in INDS])
    for k, ind in enumerate(INDS):
        r, c = k // 2 + 1, k % 2 + 1
        fig.add_trace(go.Scatter(x=nat.index, y=nat[ind], line=dict(color=T['neutral'], width=1.2), name='TB mạng lưới',
                                 legendgroup='n', showlegend=k == 0, hovertemplate='%{x|%d/%m/%Y}: %{y:.2f}<extra>Mạng lưới</extra>'), r, c)
        fig.add_trace(go.Scatter(x=s.week, y=s[ind], line=dict(color=T['s1'], width=2), name=f'Trạm {site}', legendgroup='s',
                                 showlegend=k == 0, hovertemplate='%{x|%d/%m/%Y}: %{y:.2f}<extra>Trạm ' + str(site) + '</extra>'), r, c)
    fig.update_annotations(font=dict(size=12, color=T['text2']))
    return style(fig, t, 520).update_layout(hovermode='x unified')

@app.callback(Output('season', 'figure'), Input('site', 'value'), Input('ind', 'value'), Input('yr', 'value'), Input('theme', 'data'))
def fig_season(site, ind, yr, t):
    T = THEMES[t]; d = filt(yr); s = d[d.site == site]
    m = s.groupby('month')[ind].agg(['mean', 'std']).reindex(range(1, 13))
    nat = d.groupby('month')[ind].mean()
    fig = go.Figure([go.Bar(x=m.index, y=m['mean'], error_y=dict(array=m['std'], color=T['axis'], thickness=1), name=f'Trạm {site}',
                            marker=dict(color=T['s1'], cornerradius=4), hovertemplate='Tháng %{x}: %{y:.2f}<extra>Trạm</extra>'),
                     go.Scatter(x=nat.index, y=nat.values, mode='lines+markers', name='TB mạng lưới', line=dict(color=T['neutral'], width=2),
                                marker=dict(size=8), hovertemplate='Tháng %{x}: %{y:.2f}<extra>Mạng lưới</extra>')])
    fig.update_xaxes(tickmode='array', tickvals=list(range(1, 13)), ticktext=[f'T{i}' for i in range(1, 13)])
    return style(fig, t, 320).update_layout(bargap=0.35)

@app.callback(Output('site-cls', 'figure'), Input('site', 'value'), Input('yr', 'value'), Input('theme', 'data'))
def fig_site_cls(site, yr, t):
    T = THEMES[t]; s = filt(yr); s = s[s.site == site]
    c = s.WQI_class.value_counts().reindex(CLASSES, fill_value=0)
    fig = go.Figure(go.Bar(x=[CLASS_LABEL[k] for k in CLASSES], y=c.values, marker=dict(color=[CLASS_COLOR[k] for k in CLASSES], cornerradius=4),
                           text=c.values, textposition='outside', textfont=dict(color=T['text']),
                           hovertemplate='%{x}: %{y} tuần<extra></extra>'))
    fig.update_yaxes(range=[0, max(c.max(), 1) * 1.2])
    return style(fig, t, 320, legend=False).update_layout(bargap=0.35)

@app.callback(Output('rank', 'figure'), Input('yr', 'value'), Input('ind', 'value'), Input('site', 'value'), Input('theme', 'data'))
def fig_rank(yr, ind, site, t):
    T = THEMES[t]; d = filt(yr)
    a = d.groupby('site').agg(v=(ind, 'mean'), WQI=('WQI', 'mean'), n=('WQI', 'size')).reset_index().merge(SITES, on='site')
    a = a[a.n >= 26]
    good_high = ind in ('WQI', 'DO')
    a = a.sort_values('v', ascending=not good_high)          # tốt nhất trước
    sel = pd.concat([a.tail(12), a.head(12)]).drop_duplicates('site')
    sel = sel.sort_values('v', ascending=good_high)
    colors = [CLASS_COLOR[wqi_class(w)] for w in sel.WQI]
    fig = go.Figure(go.Bar(x=sel.v, y=sel.label, orientation='h', marker=dict(color=colors, cornerradius=3,
                    line=dict(color=[T['ink'] if s == site else T['surface'] for s in sel.site], width=[2 if s == site else 0 for s in sel.site])),
                    customdata=sel[['WQI', 'n']], hovertemplate='%{y}<br>' + ind + ': %{x:.2f}<br>WQI TB: %{customdata[0]:.1f} · %{customdata[1]} tuần<extra></extra>'))
    fig.update_yaxes(tickfont=dict(size=10)); fig.update_xaxes(title_text=f'{ind} trung bình (màu = hạng WQI)')
    return style(fig, t, 620, legend=False).update_layout(margin=dict(l=210), bargap=0.25)

@app.callback(Output('slope', 'figure'), Input('site', 'value'), Input('theme', 'data'))
def fig_slope(site, t):
    T = THEMES[t]
    s = TREND.merge(SITES, on='site').sort_values('slope_WQI')
    v = s.slope_WQI.clip(-6, 6)
    col = np.where(s.slope_WQI >= 0, '#2370cd', '#d43a32')
    fig = go.Figure(go.Bar(x=np.arange(len(s)), y=v, marker=dict(color=col, line=dict(width=0)), customdata=s[['label', 'slope_WQI']],
                           hovertemplate='%{customdata[0]}<br>%{customdata[1]:+.2f} điểm/năm<extra></extra>'))
    i = np.where(s.site.values == site)[0]
    if len(i):
        fig.add_annotation(x=i[0], y=v.iloc[i[0]], text=f'Trạm {site}', showarrow=True, arrowcolor=T['text2'], font=dict(color=T['text']), ay=-40)
    fig.add_annotation(x=len(s) * 0.82, y=5.2, text=f'{(s.slope_WQI > 0).sum()} trạm cải thiện', showarrow=False, font=dict(color=T['text2']))
    fig.add_annotation(x=len(s) * 0.15, y=-5.2, text=f'{(s.slope_WQI < 0).sum()} trạm xấu đi', showarrow=False, font=dict(color=T['text2']))
    fig.update_xaxes(showticklabels=False, title_text='Các trạm (sắp theo độ dốc)'); fig.update_yaxes(title_text='điểm WQI / năm', range=[-6.5, 6.5])
    return style(fig, t, 620, legend=False).update_layout(bargap=0.1)

@app.callback(Output('heat', 'figure'), Input('yr', 'value'), Input('ind', 'value'), Input('theme', 'data'))
def fig_heat(yr, ind, t):
    d = filt(yr); m = d.groupby(['year', 'month'])[ind].mean().unstack()
    good_high = ind in ('WQI', 'DO')
    scale = [[0, '#f0f6fe'], [1, '#0e3d7e']] if good_high else [[0, '#fdf0ee'], [1, '#8a1414']]
    fig = go.Figure(go.Heatmap(z=m.values, x=[f'T{i}' for i in m.columns], y=m.index.astype(str), colorscale=scale, xgap=2, ygap=2,
                               text=np.where(np.isnan(m.values), '', np.vectorize(lambda v: f'{v:.1f}')(np.nan_to_num(m.values))), texttemplate='%{text}', textfont=dict(size=10),
                               hovertemplate='%{y} · %{x}: %{z:.2f}<extra></extra>', colorbar=dict(thickness=10, title=ind)))
    return style(fig, t, 420, legend=False)

@app.callback(Output('rmse', 'figure'), Input('target', 'value'), Input('theme', 'data'))
def fig_rmse(target, t):
    T = THEMES[t]; r = res[res.target == target].set_index('model').reindex(MODELS)
    base = r.loc['Persistence', 'RMSE']; best = best_model[target]
    col = [T['neutral'] if m == 'Persistence' else T['s1'] for m in r.index]
    fig = go.Figure(go.Bar(y=r.index, x=r.RMSE, orientation='h', marker=dict(color=col, cornerradius=4,
                           line=dict(color=[T['ink'] if m == best else T['surface'] for m in r.index], width=[2 if m == best else 0 for m in r.index])),
                           text=[f'{v:.3f}' + (' ★' if m == best else '') for m, v in zip(r.index, r.RMSE)], textposition='outside',
                           textfont=dict(color=T['text']), customdata=np.c_[r.R2, 100 * (1 - r.RMSE / base)],
                           hovertemplate='%{y}<br>RMSE %{x:.3f} · R² %{customdata[0]:.3f}<br>%{customdata[1]:+.1f}% so với Persistence<extra></extra>'))
    fig.add_vline(x=base, line=dict(color=T['neutral'], dash='dot', width=1))
    fig.update_yaxes(autorange='reversed'); fig.update_xaxes(range=[r.RMSE.min() * 0.8, r.RMSE.max() * 1.12], title_text=f'RMSE ({target})')
    return style(fig, t, 380, legend=False).update_layout(bargap=0.35, margin=dict(l=100))

@app.callback(Output('avp', 'figure'), Input('target', 'value'), Input('models', 'value'), Input('site', 'value'), Input('theme', 'data'))
def fig_avp(target, models, site, t):
    T = THEMES[t]; models = (models or [])[:3]
    a = gapify(preds[(target, 'Persistence')].query('site == @site')[['week', 'y']])
    fig = go.Figure(go.Scatter(x=pd.to_datetime(a.week), y=a.y, name='Thực tế', line=dict(color=T['ink'], width=2),
                               hovertemplate='%{x|%d/%m/%Y}: %{y:.2f}<extra>Thực tế</extra>'))
    for m, c in zip(models, [T['s1'], T['s2'], T['s3']]):
        p = gapify(preds[(target, m)].query('site == @site')[['week', 'yhat']])
        fig.add_trace(go.Scatter(x=pd.to_datetime(p.week), y=p.yhat, name=m, line=dict(color=c, width=1.6),
                                 hovertemplate='%{x|%d/%m/%Y}: %{y:.2f}<extra>' + m + '</extra>'))
    if not len(a):
        fig.add_annotation(text='Trạm này không có dữ liệu trong tập test', showarrow=False, font=dict(color=T['text2']))
    return style(fig, t, 380).update_layout(hovermode='x unified')

@app.callback(Output('mtable', 'children'), Input('target', 'value'), Input('theme', 'data'))
def mtable(target, t):
    T = THEMES[t]; r = res[res.target == target].set_index('model').reindex(MODELS)
    base = r.loc['Persistence', 'RMSE']
    rows = [{'Mô hình': m, 'MAE': round(x.MAE, 3), 'RMSE': round(x.RMSE, 3), 'R²': round(x.R2, 3),
             'ΔRMSE': '–' if m == 'Persistence' else f'{100 * (1 - x.RMSE / base):+.1f}%'} for m, x in r.iterrows()]
    return dash_table.DataTable(rows, [{'name': c, 'id': c} for c in rows[0]], style_as_list_view=True,
        style_cell=dict(backgroundColor=T['surface'], color=T['text'], border=f'1px solid {T["grid"]}', fontFamily='Inter, Segoe UI',
                        fontSize=13, padding='8px 12px', textAlign='right'),
        style_cell_conditional=[{'if': {'column_id': 'Mô hình'}, 'textAlign': 'left'}],
        style_header=dict(backgroundColor=T['surface'], color=T['text2'], fontWeight='600', borderBottom=f'2px solid {T["axis"]}'),
        style_data_conditional=[{'if': {'filter_query': f'{{Mô hình}} = "{best_model[target]}"'}, 'fontWeight': '700',
                                 'backgroundColor': 'rgba(37,125,224,0.10)'}])

@app.callback(Output('scatter', 'figure'), Input('target', 'value'), Input('theme', 'data'))
def fig_scatter(target, t):
    T = THEMES[t]; m = best_model[target]; d = preds[(target, m)]
    d = d.sample(min(len(d), 4000), random_state=1)
    lo, hi = np.percentile(d.y, [0.5, 99.5])
    fig = go.Figure([go.Scattergl(x=d.y, y=d.yhat, mode='markers', marker=dict(size=4, color=T['s1'], opacity=0.35),
                                  hovertemplate='Thực tế %{x:.2f} · Dự báo %{y:.2f}<extra></extra>', name=m),
                     go.Scatter(x=[lo, hi], y=[lo, hi], mode='lines', line=dict(color=T['s2'], dash='dash', width=1.5), name='y = x', hoverinfo='skip')])
    r2 = res[(res.target == target) & (res.model == m)].R2.iloc[0]
    fig.update_layout(title=dict(text=f'{m} · R² = {r2:.3f}', x=0.02))
    fig.update_xaxes(range=[lo, hi], title_text='Thực tế'); fig.update_yaxes(range=[lo, hi], title_text='Dự báo')
    return style(fig, t, 380, legend=False)

@app.callback(Output('bench', 'figure'), Input('theme', 'data'))
def fig_bench(t):
    T = THEMES[t]; b = BENCH.iloc[::-1]
    best = BENCH.warm_s.idxmin()
    fig = go.Figure(go.Bar(y=b.config, x=b.warm_s, orientation='h', marker=dict(color=[T['s1'] if i == best else T['neutral'] for i in b.index], cornerradius=4),
                           text=[f'{v:.1f}s · ×{s:.2f}' for v, s in zip(b.warm_s, b.speedup_vs_default)], textposition='outside',
                           textfont=dict(color=T['text']), hovertemplate='%{y}<br>%{x:.2f}s<extra></extra>'))
    fig.update_xaxes(range=[0, b.warm_s.max() * 1.35], title_text='giây')
    return style(fig, t, 340, legend=False).update_layout(margin=dict(l=230), bargap=0.35)

@app.callback(Output('win', 'figure'), Input('theme', 'data'))
def fig_win(t):
    T = THEMES[t]
    w = win_df.copy()
    fig = make_subplots(rows=1, cols=3, subplot_titles=TARGETS, horizontal_spacing=0.1)
    for k, tg in enumerate(TARGETS):
        y = w[f'val_RMSE_{tg}']
        fig.add_trace(go.Scatter(x=w.window.astype(str), y=y, mode='lines+markers', line=dict(color=T['s1'], width=2),
                                 marker=dict(size=8, color=[T['s2'] if v == y.min() else T['s1'] for v in y]),
                                 hovertemplate='Cửa sổ %{x} tuần: %{y:.3f}<extra>' + tg + '</extra>'), 1, k + 1)
    fig.update_annotations(font=dict(size=12, color=T['text2'])); fig.update_xaxes(title_text='tuần')
    return style(fig, t, 340, legend=False)

@app.callback(Output('cv', 'figure'), Input('theme', 'data'))
def fig_cv(t):
    T = THEMES[t]
    fig = go.Figure([go.Bar(x=[f'Fold {f}<br>từ {d}' for f, d in zip(g.fold, g.test_from)], y=g.R2, name=tg, marker=dict(color=c, cornerradius=4),
                            hovertemplate=tg + ' · %{x}<br>R² %{y:.3f}<extra></extra>')
                     for (tg, g), c in zip([(k, cv[cv.target == k]) for k in TARGETS], [T['s1'], T['s2'], T['s3']])])
    fig.update_yaxes(range=[0.75, 0.92], title_text='R²')
    return style(fig, t, 320).update_layout(barmode='group', bargap=0.3, bargroupgap=0.08)

if __name__ == '__main__':
    app.run(debug=False, port=int(os.environ.get('PORT', 8060)), threaded=False)  # callback song song làm segfault trên Windows
