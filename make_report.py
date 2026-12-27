"""Sinh báo cáo 4 trang A4 từ output/results.pkl + output/spark_benchmark.csv.
Dùng: .venv\\Scripts\\python.exe make_report.py   → output/report/BaoCao_HackData1.html (+ .pdf qua Edge)
"""
import base64, io, os, pickle, subprocess
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'output/report'; os.makedirs(OUT, exist_ok=True)
R = pickle.load(open('output/results.pkl', 'rb'))
bench = pd.read_csv('output/spark_benchmark.csv')
pdf, site_agg, trend, lim, res, cv, win_df, preds = (R[k] for k in ['pdf', 'site_agg', 'trend', 'lim', 'res', 'cv', 'win_df', 'preds'])
n0, n1, out_tab, best_model, split = R['n0'], R['n1'], R['out_tab'], R['best_model'], R['split']
TARGETS = ['pH', 'CODMn', 'WQI']
ORDER = ['Persistence', 'RF (Spark)', 'GBT (Spark)', 'XGBoost', 'LSTM', 'GRU', 'BiLSTM']
CLASS_COLORS = {'1-Rất tốt': '#1f77b4', '2-Tốt': '#2ca02c', '3-Trung bình': '#e6c800',
                '4-Kém': '#ff7f0e', '5-Ô nhiễm nặng': '#d62728', '6-Rất nặng': '#7b1fa2'}
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.spines.top': False, 'axes.spines.right': False})

def wqi_class(v):
    return ('1-Rất tốt' if v >= 91 else '2-Tốt' if v >= 76 else '3-Trung bình' if v >= 51
            else '4-Kém' if v >= 26 else '5-Ô nhiễm nặng' if v >= 10 else '6-Rất nặng')

IMG_DIR = 'prototype/images'; os.makedirs(IMG_DIR, exist_ok=True)
def img(fig, name):
    fig.savefig(f'{IMG_DIR}/{name}.png', dpi=220, bbox_inches='tight')     # dùng cho báo cáo LaTeX
    b = io.BytesIO(); fig.savefig(b, format='png', dpi=200, bbox_inches='tight'); plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()

# ---------- Hình 1: bản đồ WQI + xu hướng năm + cơ cấu hạng ----------
site_agg['class'] = site_agg.WQI_mean.apply(wqi_class)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.0), gridspec_kw={'width_ratios': [1.3, 1, 1]})
for c, g in site_agg.groupby('class'):
    ax[0].scatter(g.lon, g.lat, s=14, c=CLASS_COLORS[c], label=c, edgecolors='k', linewidths=0.2)
ax[0].set_title('(a) WQI trung bình theo trạm (149 trạm)'); ax[0].set_xlabel('Kinh độ'); ax[0].set_ylabel('Vĩ độ')
ax[0].legend(fontsize=6, loc='lower right', frameon=False)
yr = pdf.groupby(pdf.week.dt.year).WQI.mean()
ax[1].plot(yr.index, yr.values, 'o-', color='#1f77b4'); ax[1].set_title('(b) WQI trung bình theo năm')
mo = pdf.groupby(pdf.week.dt.month).WQI.mean()
ax1b = ax[1].twiny(); ax1b.plot(mo.index, mo.values, 's--', color='#ff7f0e', ms=3); ax1b.set_xlabel('Tháng (đường cam)', fontsize=7)
ax[1].set_xlabel('Năm (đường xanh)'); ax[1].set_ylabel('WQI')
cy = pdf.assign(year=pdf.week.dt.year).groupby(['year', 'WQI_class']).size().unstack(fill_value=0)
cy = cy.div(cy.sum(axis=1), axis=0) * 100
cy.plot.bar(stacked=True, ax=ax[2], color=[CLASS_COLORS[c] for c in cy.columns], width=0.85, legend=False)
ax[2].set_title('(c) Cơ cấu hạng WQI theo năm (%)'); ax[2].set_xlabel(''); ax[2].tick_params(axis='x', rotation=60)
fig.tight_layout(); FIG1 = img(fig, 'fig1_wqi')

# ---------- Hình 2: thông số giới hạn + xu hướng trạm ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 2.4))
l = lim.set_index('limiting')['count'].sort_values()
ax[0].barh(l.index, l.values / l.sum() * 100, color='#d62728'); ax[0].set_title('(a) Thông số giới hạn khi WQI < 51 (% quan trắc)')
for i, v in enumerate(l.values / l.sum() * 100): ax[0].text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=7)
ax[1].hist(trend.slope_WQI.clip(-6, 6), bins=40, color='#2ca02c'); ax[1].axvline(0, color='k', ls='--', lw=0.8)
ax[1].set_title('(b) Phân bố độ dốc WQI theo trạm (điểm/năm)'); ax[1].set_xlabel('slope (cắt ở ±6)')
fig.tight_layout(); FIG2 = img(fig, 'fig2_limit_trend')

# ---------- Hình 3: RMSE so sánh + Actual vs Predicted ----------
fig, ax = plt.subplots(1, 3, figsize=(10, 2.5))
for i, t in enumerate(TARGETS):
    r = res[res.target == t].set_index('model').reindex(ORDER)['RMSE']
    cols = ['#999' if m == 'Persistence' else '#2ca02c' if m == best_model[t] else '#1f77b4' for m in r.index]
    ax[i].bar(range(len(r)), r.values, color=cols); ax[i].set_xticks(range(len(r))); ax[i].set_xticklabels(r.index, rotation=45, ha='right')
    ax[i].set_ylim(r.min() * 0.85, r.max() * 1.05); ax[i].set_title(f'RMSE test – {t}')
fig.tight_layout(); FIG3 = img(fig, 'fig3_rmse')

site_counts = preds[('WQI', 'GRU')].site.value_counts()
cand = [s for s in site_counts.index[:40]]
var = {s: preds[('WQI', 'GRU')].query('site == @s').y.std() for s in cand}
show_site = max(var, key=var.get)
fig, ax = plt.subplots(1, 3, figsize=(10, 2.5))
for i, t in enumerate(TARGETS):
    a = preds[(t, 'XGBoost')].query('site == @show_site').sort_values('week')
    ax[i].plot(pd.to_datetime(a.week), a.y, 'k-', lw=1.6, label='Actual')
    for m, c in [('XGBoost', '#1f77b4'), ('GRU', '#d62728')]:
        p = preds[(t, m)].query('site == @show_site').sort_values('week')
        ax[i].plot(pd.to_datetime(p.week), p.yhat, lw=0.9, color=c, label=m)
    ax[i].set_title(f'{t} – trạm {show_site}'); ax[i].tick_params(axis='x', rotation=30)
ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); FIG4 = img(fig, 'fig4_actual_pred_ts')

fig, ax = plt.subplots(1, 3, figsize=(10, 2.6))
for i, t in enumerate(TARGETS):
    d = preds[(t, best_model[t])]
    lo, hi = np.percentile(d.y, [0.5, 99.5])
    ax[i].scatter(d.y, d.yhat, s=1.5, alpha=0.25); ax[i].plot([lo, hi], [lo, hi], 'r--', lw=0.8)
    ax[i].set_xlim(lo, hi); ax[i].set_ylim(lo, hi); ax[i].set_xlabel('Actual'); ax[i].set_ylabel('Predicted')
    r2 = 1 - ((d.y - d.yhat) ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum()
    ax[i].set_title(f'{t} – {best_model[t]} (R² = {r2:.3f})')
fig.tight_layout(); FIG5 = img(fig, 'fig5_scatter')

# ---------- Hình 6: Spark benchmark ----------
fig, ax = plt.subplots(figsize=(5.2, 2.2))
b = bench.iloc[::-1]
ax.barh(b.config, b.warm_s, color='#1f77b4')
for i, (v, s) in enumerate(zip(b.warm_s, b.speedup_vs_default)): ax.text(v + 0.3, i, f'{v:.1f}s  (×{s:.2f})', va='center', fontsize=7)
ax.set_xlabel('Thời gian ETL (giây, lần chạy thứ 2)'); ax.set_xlim(0, b.warm_s.max() * 1.35)
fig.tight_layout(); FIG6 = img(fig, 'fig6_spark')

# ---------- Số liệu & bảng ----------
d = preds[('WQI', best_model['WQI'])]
cls_acc = (d.y.apply(wqi_class) == d.yhat.apply(wqi_class)).mean()
_c = d.assign(c=d.y.apply(wqi_class), ok=d.y.apply(wqi_class) == d.yhat.apply(wqi_class)).groupby('c').ok.mean()
cls_by = ', '.join(f'{k[2:]} {v*100:.0f}%' for k, v in _c.items())
cls_pct = (pdf.WQI_class.value_counts(normalize=True).sort_index() * 100)
base = res[res.model == 'Persistence'].set_index('target')['RMSE']
res['gain'] = 100 * (1 - res.RMSE / res.target.map(base))

def model_table():
    h = '<tr><th rowspan=2>Mô hình</th>' + ''.join(f'<th colspan=4>{t}</th>' for t in TARGETS) + '</tr><tr>' + \
        ''.join('<th>MAE</th><th>RMSE</th><th>R²</th><th>ΔRMSE</th>' for _ in TARGETS) + '</tr>'
    rows = []
    for m in ORDER:
        cells = []
        for t in TARGETS:
            r = res[(res.model == m) & (res.target == t)].iloc[0]
            best = ' class="best"' if best_model[t] == m else ''
            g = '–' if m == 'Persistence' else f'{r.gain:+.1f}%'
            cells.append(f'<td>{r.MAE:.3f}</td><td{best}>{r.RMSE:.3f}</td><td>{r.R2:.3f}</td><td>{g}</td>')
        rows.append(f'<tr><td class="l">{m}</td>' + ''.join(cells) + '</tr>')
    return '<table>' + h + ''.join(rows) + '</table>'

cvm = cv.groupby('target')[['RMSE', 'R2']].agg(['mean', 'std'])
cv_tab = '<table><tr><th>Chỉ số</th><th>RMSE (TB ± std)</th><th>R² (TB ± std)</th></tr>' + ''.join(
    f'<tr><td>{t}</td><td>{cvm.loc[t, ("RMSE", "mean")]:.3f} ± {cvm.loc[t, ("RMSE", "std")]:.3f}</td>'
    f'<td>{cvm.loc[t, ("R2", "mean")]:.3f} ± {cvm.loc[t, ("R2", "std")]:.3f}</td></tr>' for t in TARGETS) + '</table>'
win_tab = '<table><tr><th>Cửa sổ (tuần)</th>' + ''.join(f'<th>{w}</th>' for w in win_df.window) + '</tr>' + ''.join(
    f'<tr><td>val RMSE {t}</td>' + ''.join(
        f'<td{" class=best" if v == win_df[f"val_RMSE_{t}"].min() else ""}>{v:.3f}</td>' for v in win_df[f'val_RMSE_{t}']) + '</tr>'
    for t in TARGETS) + '</table>'
etl_tab = '<table><tr><th>Chỉ số</th><th>Trước lọc</th><th>Sau lọc</th><th>Loại bỏ</th></tr>' + ''.join(
    f'<tr><td>{r.ind}</td><td>{r.before:,}</td><td>{r.after:,}</td><td>{r.removed} ({r["removed_%"]:.2f}%)</td></tr>'
    for _, r in out_tab.iterrows()) + '</table>'
stats = pdf[['pH', 'DO', 'NH4N', 'CODMn', 'WQI']].describe().T
stat_tab = '<table><tr><th>Chỉ số</th><th>TB</th><th>Std</th><th>P25</th><th>Trung vị</th><th>P75</th><th>Max</th></tr>' + ''.join(
    f'<tr><td>{i}</td><td>{r["mean"]:.2f}</td><td>{r["std"]:.2f}</td><td>{r["25%"]:.2f}</td><td>{r["50%"]:.2f}</td><td>{r["75%"]:.2f}</td><td>{r["max"]:.1f}</td></tr>'
    for i, r in stats.iterrows()) + '</table>'
worst = site_agg.nsmallest(3, 'WQI_mean')
worst_txt = '; '.join(f'{r["name"]} (WQI {r.WQI_mean:.1f}, NH4-N {r.NH4N:.1f} mg/l)' for _, r in worst.iterrows())
limp = (lim.set_index('limiting')['count'] / lim['count'].sum() * 100).round(1)
bp = R['best_params']
fast = bench.loc[bench.warm_s.idxmin()]
nimp, nwor = int((trend.slope_WQI > 0).sum()), int((trend.slope_WQI < 0).sum())
g = lambda t, m: res[(res.target == t) & (res.model == m)].iloc[0]

html = f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Báo cáo HackData 1</title>
<style>
@page {{ size: A4; margin: 12mm 13mm; }}
body {{ font-family: 'Segoe UI', Arial, sans-serif; font-size: 9.2pt; line-height: 1.35; color: #111; margin: 0; }}
h1 {{ font-size: 14pt; margin: 0 0 2px; color: #0b3d91; }} .sub {{ color: #444; margin-bottom: 6px; font-size: 8.6pt; }}
h2 {{ font-size: 10.8pt; color: #0b3d91; border-bottom: 1.2px solid #0b3d91; margin: 8px 0 4px; padding-bottom: 1px; }}
p {{ margin: 3px 0; text-align: justify; }} ul {{ margin: 2px 0 3px 16px; padding: 0; }} li {{ margin: 1px 0; }}
table {{ border-collapse: collapse; margin: 3px auto; font-size: 8pt; }}
th, td {{ border: 1px solid #aaa; padding: 1.5px 5px; text-align: center; }} th {{ background: #e8eef8; }}
td.l {{ text-align: left; }} td.best {{ background: #c6efce; font-weight: 600; }}
img {{ width: 100%; display: block; margin: 2px 0; }} .cap {{ font-size: 7.8pt; color: #444; text-align: center; margin: 0 0 4px; }}
.two {{ display: flex; gap: 10px; align-items: flex-start; }} .two > div {{ flex: 1; }}
.page {{ page-break-after: always; }} .note {{ font-size: 8pt; color: #333; }}
</style></head><body>

<div class="page">
<h1>HackData 1: Phân tích và dự báo chất lượng nước bằng PySpark</h1>
<div class="sub">Nhóm 14 &nbsp;|&nbsp; Sinh viên: Phan Thanh Tấn – 2213076 &nbsp;|&nbsp; Dữ liệu: China Water Quality Monitoring (CNEMC/NMEMC/GRQA) &nbsp;|&nbsp;
Mã nguồn: <i>HackData1_WaterQuality.ipynb</i>, <i>HackData1_Spark_Benchmark.ipynb</i> &nbsp;|&nbsp; Video/Dashboard: ………………</div>

<h2>1. Dữ liệu và xử lý ETL bằng PySpark</h2>
<p>Dữ liệu chính cho dự báo là <b>weekly_land.csv</b>: 149 trạm sông/hồ, đo hằng tuần pH, DO, NH4-N, CODMn trong giai đoạn 10/2007–12/2018.
<b>full_dataset.csv</b> (336 nghìn dòng, 2.384 trạm sông và biển) dùng cho thống kê và bản đồ.
Do các trạm sông chỉ đo <b>CODMn</b> (chỉ số pemanganat), CODMn được dùng làm chỉ số COD để dự báo.
Toàn bộ ETL chạy trên Spark DataFrame: đọc CSV với schema khai báo trước, chuẩn hóa ba định dạng ngày khác nhau và đơn vị (µg/l → mg/l),
lọc nhiễu hai lớp (miền giá trị vật lý, sau đó IQR với k = 3 theo từng trạm × chỉ số bằng <code>percentile_approx</code>),
pivot sang dạng rộng, dựng lưới trạm × tuần đều nhau bằng <code>sequence/explode</code>, và điền giá trị thiếu bằng forward-fill tối đa 4 tuần
(<code>last(ignorenulls)</code> trên Window).</p>
<div class="two"><div>{etl_tab}<p class="cap">Bảng 1. Số dòng trước và sau lọc nhiễu (weekly_land). Tổng: {n0:,} → {n1:,} dòng ({100*(n0-n1)/n0:.2f}% bị loại).</p></div>
<div>{stat_tab}<p class="cap">Bảng 2. Thống kê mô tả trên lưới trạm × tuần sau làm sạch ({len(pdf):,} dòng, mg/l).</p></div></div>
<p>NH4-N bị loại nhiều nhất (1,56%) vì phân bố lệch phải mạnh: trung vị 0,25 mg/l nhưng có giá trị lên tới 45,7 mg/l.
Hệ số k = 3 giữ lại các đợt ô nhiễm thật và chỉ loại các giá trị bất thường so với chính lịch sử của trạm đó.</p>

<h2>2. Chỉ số WQI và kết quả phân tích</h2>
<p>WQI được tính theo cấu trúc <b>VN_WQI (QĐ 1460/QĐ-TCMT)</b>: WQI = (WQI<sub>pH</sub>/100) × trung bình(WQI<sub>DO</sub>, WQI<sub>CODMn</sub>, WQI<sub>NH4</sub>).
Thang điểm pH lấy theo QĐ 1460. Ngưỡng của DO, CODMn và NH4-N lấy theo 5 cấp chất lượng của GB 3838-2002 (cấp I–V tương ứng q = 100/75/50/25/10), vì QĐ 1460 không có ngưỡng cho CODMn.
Toàn bộ phép tính được viết bằng biểu thức Spark (<code>when</code>), không dùng UDF Python.</p>
<img src="{FIG1}"><p class="cap">Hình 1. (a) WQI trung bình theo trạm; (b) xu hướng theo năm (xanh) và theo tháng (cam); (c) cơ cấu hạng WQI theo năm.</p>
<ul>
<li><b>Cơ cấu chất lượng:</b> {cls_pct.iloc[0]:.1f}% số quan trắc ở hạng Rất tốt, {cls_pct.iloc[1]:.1f}% Tốt, {cls_pct.iloc[2]:.1f}% Trung bình;
{cls_pct.iloc[3:].sum():.1f}% ở mức Kém hoặc tệ hơn.</li>
<li><b>Xu hướng:</b> WQI trung bình tăng đều từ {yr.iloc[0]:.1f} (2007) lên {yr.max():.1f} ({yr.idxmax()}). {nimp}/{nimp+nwor} trạm có độ dốc dương
(trung vị {trend.slope_WQI.median():+.2f} điểm/năm), cho thấy chất lượng nước sông được cải thiện rõ trong giai đoạn 2007–2018.</li>
<li><b>Mùa vụ:</b> WQI thấp nhất vào tháng 6–8 (khoảng {mo.loc[6:8].mean():.1f}) và cao nhất vào tháng 10–12 (khoảng {mo.loc[10:12].mean():.1f}).
Nguyên nhân có thể là nhiệt độ cao vào mùa hè làm giảm DO hòa tan, đồng thời mưa lũ cuốn theo chất hữu cơ.</li>
</ul>
</div>

<div class="page">
<img src="{FIG2}"><p class="cap">Hình 2. (a) Thông số có điểm phụ q thấp nhất (thông số giới hạn) khi WQI &lt; 51; (b) phân bố độ dốc WQI (điểm/năm) của 148 trạm có ít nhất 2 năm dữ liệu.</p>
<ul>
<li><b>Thông số giới hạn:</b> khi nước ở mức Kém trở xuống, NH4-N là nguyên nhân chính ({limp.get('NH4N', 0):.1f}%), tiếp theo là DO ({limp.get('DO', 0):.1f}%) và CODMn ({limp.get('CODMn', 0):.1f}%).
pH hầu như không phải yếu tố gây ô nhiễm ({limp.get('pH', 0):.1f}%). Ô nhiễm ở đây chủ yếu là <b>ô nhiễm hữu cơ và dinh dưỡng</b> (nước thải sinh hoạt, chăn nuôi).</li>
<li><b>Trạm kém nhất:</b> {worst_txt}. Các trạm kém nhất đều nằm ở miền Bắc và Đông Bắc Trung Quốc, nơi nguồn nước ít mà dân cư và công nghiệp tập trung đông.</li>
<li><b>Dashboard</b> (Plotly + Dash, kèm bản HTML tĩnh <i>dashboard_static.html</i>): bản đồ WQI và bản đồ xu hướng theo trạm, chuỗi thời gian từng chỉ số có dropdown chọn trạm,
heatmap năm × tháng, boxplot so sánh 15 trạm tốt nhất và 15 trạm kém nhất, so sánh sông và biển. Dashboard cho phép chọn trạm bằng cách click lên bản đồ và lọc theo khoảng năm.</li>
</ul>

<h2>3. Mô hình dự báo pH, COD (CODMn), WQI cho tuần kế tiếp</h2>
<p><b>Thiết lập:</b> 69 đặc trưng được tạo bằng Spark Window: giá trị hiện tại, lag 1–4 tuần, trung bình và độ lệch chuẩn trượt 4 và 12 tuần của 5 biến, mã hóa sin/cos tuần trong năm, và tọa độ trạm.
Dữ liệu được chia <b>theo thời gian</b>: train trước {split['VAL_START'].date()}, validation đến {split['TEST_START'].date()}, test từ {split['TEST_START'].date()} đến 12/2018.
Tham số được chọn trên tập validation, sau đó mô hình được huấn luyện lại trên train + validation.
Các mô hình gồm: <b>RF và GBT của Spark MLlib</b> (grid search: RF chọn {int(bp[('WQI','RF (Spark)')]['numTrees'])} cây, độ sâu {int(bp[('WQI','RF (Spark)')]['maxDepth'])};
GBT chọn {int(bp[('WQI','GBT (Spark)')]['maxIter'])} vòng, độ sâu {int(bp[('WQI','GBT (Spark)')]['maxDepth'])}), <b>XGBoost</b> (dùng early stopping; với WQI chọn
depth {int(bp[('WQI','XGBoost')]['max_depth'])}, lr {bp[('WQI','XGBoost')]['learning_rate']}, {int(bp[('WQI','XGBoost')]['n_estimators'])} cây),
và <b>LSTM / GRU / BiLSTM</b> (2 lớp 64→32, Dropout 0,2, cửa sổ trượt 12 tuần, dự báo đồng thời 3 chỉ số, chuẩn hóa MinMax chỉ fit trên train).
Mốc so sánh là <b>Persistence</b> (giá trị tuần sau = giá trị tuần này).</p>
{model_table()}
<p class="cap">Bảng 3. Kết quả trên tập test. ΔRMSE = % giảm RMSE so với Persistence (dương là tốt hơn). Ô tô xanh là mô hình có RMSE thấp nhất.</p>
<img src="{FIG3}"><p class="cap">Hình 3. RMSE trên tập test (xám: Persistence; xanh lá: mô hình tốt nhất).</p>
</div>

<div>
<p><b>Nhận xét:</b></p>
<ul>
<li><b>Mốc Persistence rất mạnh</b> (R² khoảng 0,85–0,87) vì chất lượng nước có quán tính cao giữa các tuần. Vượt được mốc này mới là phần giá trị thật mà mô hình mang lại.</li>
<li><b>WQI:</b> GRU tốt nhất (RMSE {g('WQI','GRU').RMSE:.2f}, R² {g('WQI','GRU').R2:.3f}), giảm {g('WQI','GRU').gain:.1f}% RMSE so với Persistence;
BiLSTM ({g('WQI','BiLSTM').gain:+.1f}%) và XGBoost ({g('WQI','XGBoost').gain:+.1f}%) đứng sau. Mạng hồi quy tận dụng được tốt chuỗi 12 tuần để nhận ra mùa vụ và các đợt suy giảm.</li>
<li><b>pH:</b> GRU tốt nhất (R² {g('pH','GRU').R2:.3f}, {g('pH','GRU').gain:+.1f}%). Các mô hình cây chỉ ngang Persistence vì pH dao động rất hẹp (độ lệch chuẩn 0,55).</li>
<li><b>CODMn:</b> chỉ XGBoost ngang được Persistence (RMSE {g('CODMn','XGBoost').RMSE:.3f} so với {g('CODMn','Persistence').RMSE:.3f}). Các mô hình khác kém hơn rõ,
có thể do CODMn có đuôi rất dài (tối đa 99,8 mg/l): RF và GBT bị kéo về trung bình ở các giá trị cực trị, còn RNN với chuẩn hóa MinMax bị nén độ phân giải ở vùng giá trị thấp.</li>
<li>Với WQI và pH, MAE của các mô hình tốt nhất cao hơn Persistence trong khi RMSE thấp hơn. Mô hình làm mượt dự báo: sai nhỏ ở nhiều tuần ổn định nhưng giảm được các sai số lớn ở tuần biến động mạnh.</li>
</ul>

<h2>4. Kiểm chứng mô hình</h2>
<img src="{FIG4}"><p class="cap">Hình 4. Actual và Predicted trên tập test tại trạm {show_site} (trạm có WQI biến động mạnh nhất trong 40 trạm có nhiều tuần test nhất).</p>
<img src="{FIG5}"><p class="cap">Hình 5. Scatter Actual và Predicted của mô hình tốt nhất cho từng chỉ số (đường đỏ: y = x).</p>
<div class="two"><div>{cv_tab}<p class="cap">Bảng 4. Cross-validation theo thời gian (expanding window, 4 fold) với XGBoost.</p></div>
<div>{win_tab}<p class="cap">Bảng 5. Ảnh hưởng của kích thước cửa sổ trượt tới LSTM (RMSE trên tập validation).</p></div></div>
<ul>
<li><b>Độ ổn định:</b> R² qua 4 fold dao động ít ({cvm.loc['WQI',('R2','mean')]:.3f} ± {cvm.loc['WQI',('R2','std')]:.3f} với WQI). RMSE nhìn chung giảm ở các fold sau,
do mô hình có thêm dữ liệu huấn luyện và nước ít biến động hơn ở giai đoạn cuối.</li>
<li><b>Phân hạng:</b> khi xếp hạng WQI từ giá trị dự báo bằng {best_model['WQI']}, {cls_acc*100:.1f}% số tuần trên tập test được xếp đúng hạng.
Tỷ lệ xếp đúng theo hạng thực tế: {cls_by}.</li>
<li><b>Cửa sổ trượt:</b> cửa sổ 4 tuần cho RMSE validation thấp nhất cho cả 3 chỉ số. Cửa sổ dài (52 tuần) làm giảm khoảng 23% số mẫu huấn luyện vì cần đoạn dữ liệu liên tục dài.
Mô hình trong Bảng 3 dùng cửa sổ 12 tuần, nên chuyển sang cửa sổ 4 tuần là hướng cải thiện tiếp theo.</li>
</ul>

<h2>5. Tối ưu cấu hình Spark (điểm cộng)</h2>
<div class="two"><div style="flex:1.1"><img src="{FIG6}"><p class="cap">Hình 6. Thời gian chạy cùng một pipeline ETL (đọc, làm sạch, pivot, WQI, 3 phép tổng hợp) theo cấu hình.</p></div>
<div style="flex:1"><ul>
<li>Mặc định 1 core và 200 shuffle partitions mất {bench.warm_s.iloc[0]:.1f}s. Tăng lên 2 core hoặc dùng đủ 8 luồng CPU giảm còn khoảng {bench.warm_s.iloc[1]:.1f}–{bench.warm_s.iloc[2]:.1f}s.</li>
<li>Dùng đủ core và giảm <code>shuffle.partitions</code> từ 200 xuống 8 thì nhanh hơn mặc định ×{bench.speedup_vs_default.iloc[3]:.2f}. Với vài trăm nghìn dòng, 200 partition sinh ra quá nhiều task nhỏ và chi phí lập lịch lớn hơn phần tính toán.</li>
<li>Thêm <code>cache()</code> cho DataFrame dùng lại 3 lần (và tăng driver memory lên 8g) giúp nhanh nhất: <b>{fast.warm_s:.1f}s, ×{fast.speedup_vs_default:.2f}</b> so với mặc định.</li>
<li class="note">Benchmark chạy trên Windows (i5-8300H, 8 luồng, 16 GB RAM). Hai cấu hình đọc Parquet chỉ chạy được trên Colab/Linux và không có trong hình.</li>
</ul></div></div>

<h2>6. Kết luận</h2>
<p>Pipeline PySpark xử lý toàn bộ khoảng 670 nghìn dòng dữ liệu thô và dựng được bộ dữ liệu tuần đều nhau cho 149 trạm. WQI cho thấy chất lượng nước sông được cải thiện rõ trong giai đoạn 2007–2018,
và ô nhiễm còn lại chủ yếu đến từ NH4-N và DO ở các trạm miền Bắc. Về dự báo, <b>GRU tốt nhất cho WQI và pH</b> (R² {g('WQI','GRU').R2:.3f} và {g('pH','GRU').R2:.3f}),
còn <b>XGBoost tốt nhất cho CODMn</b> (R² {g('CODMn','XGBoost').R2:.3f}). Persistence là mốc so sánh rất khó vượt với chuỗi có quán tính cao.
Hướng cải thiện: dùng cửa sổ 4 tuần, biến đổi log cho CODMn và NH4-N để giảm ảnh hưởng của đuôi dài, và thêm đặc trưng của các trạm lân cận trên cùng lưu vực.</p>
</body></html>"""

hp = os.path.abspath(f'{OUT}/BaoCao_HackData1.html'); open(hp, 'w', encoding='utf-8').write(html)
pp = os.path.abspath(f'{OUT}/BaoCao_HackData1.pdf')
edge = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
subprocess.run([edge, '--headless', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pp}', 'file:///' + hp.replace('\\', '/')],
               check=True, timeout=120)
print('HTML:', hp); print('PDF :', pp)
