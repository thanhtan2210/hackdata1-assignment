"""Sinh file HackData1_WaterQuality.ipynb. Chạy: python build_notebook.py"""
import json

import os, sys
cells = []
def save_nb(path, protect=False):
    # protect=True: không ghi đè notebook đã có output (tránh mất kết quả đã chạy), trừ khi chạy với --force
    global cells
    nb = {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
          "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 0}
    has_out = False
    if protect and os.path.exists(path) and "--force" not in sys.argv:
        old = json.load(open(path, encoding="utf-8"))
        has_out = any(c.get("outputs") for c in old["cells"] if c["cell_type"] == "code")
    if has_out:
        print("SKIP", path, "(already has outputs; use --force to overwrite)")
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        print("OK", path, len(cells), "cells")
    cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# HackData 1 – Phân tích & Dự báo chất lượng nước (PySpark + ML + DL)

**Dataset:** China Water Quality Monitoring (CNEMC / NMEMC / GRQA) – thư mục `china_data_all/`.

| Bước | Nội dung |
|---|---|
| 0 | Cài đặt, khởi tạo Spark, đọc dữ liệu từ Google Drive |
| 1 | ETL với PySpark: chuẩn hóa ngày/đơn vị, loại nhiễu, xử lý thiếu, tính **WQI** |
| 2 | Thống kê mô tả + Dashboard (Plotly / Dash) |
| 3 | Mô hình dự báo **pH, COD (CODMn), WQI** tuần kế tiếp: Spark MLlib RF/GBT, XGBoost, LSTM/GRU |
| 4 | Validation: chia train/test theo thời gian, biểu đồ Actual vs Predicted |
| 5 | (Điểm cộng) Benchmark cấu hình Spark |

> **Ghi chú về COD:** các trạm sông (CNEMC) đo **CODMn** (chỉ số pemanganat) chứ không đo COD-Cr. Notebook dùng CODMn làm chỉ số COD để dự báo; COD-Cr chỉ có ở trạm biển và được dùng trong phần thống kê.
""")

md("## 0. Cài đặt & khởi tạo")
CELL_ENV = r"""
import sys
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    get_ipython().system('pip -q install pyspark xgboost dash plotly')
print('Môi trường:', 'Google Colab' if IN_COLAB else 'Local')
"""
code(CELL_ENV)
CELL_PATHS = r"""
import os
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    # >>> Sửa đường dẫn này cho đúng thư mục chứa dữ liệu trên Drive của nhóm <<<
    DATA_DIR = '/content/drive/MyDrive/china_data_all'
    OUT_DIR  = '/content/drive/MyDrive/hackdata1_output'
    WORK_DIR = '/content/work'                     # ổ đĩa local của Colab (nhanh hơn Drive) cho file tạm
else:
    DATA_DIR = os.path.abspath('china_data_all').replace('\\', '/')
    OUT_DIR  = os.path.abspath('output').replace('\\', '/')
    WORK_DIR = os.path.abspath('work').replace('\\', '/')
for d in (OUT_DIR, WORK_DIR): os.makedirs(d, exist_ok=True)
print(os.listdir(DATA_DIR))
"""
code(CELL_PATHS)
CELL_SPARK = r"""
import time, warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px, plotly.graph_objects as go
from pyspark.sql import SparkSession, functions as F, Window
from pyspark.sql.types import *
warnings.filterwarnings('ignore')

def build_spark(master='local[*]', driver_mem='8g', shuffle_parts=8, app='HackData1'):
    return (SparkSession.builder.master(master).appName(app)
            .config('spark.driver.memory', driver_mem)
            .config('spark.sql.shuffle.partitions', shuffle_parts)
            .config('spark.sql.adaptive.enabled', 'true')
            .config('spark.sql.ansi.enabled', 'false')              # to_date trả null thay vì lỗi
            .config('spark.sql.legacy.timeParserPolicy', 'CORRECTED')
            .getOrCreate())

spark = build_spark()

# Trên Windows không có winutils/HADOOP_HOME thì Spark không ghi được file local → ghi Parquet qua pyarrow.
# Trên Colab/Linux: ghi phân tán bằng Spark như bình thường.
NATIVE_WRITE = os.name != 'nt' or bool(os.environ.get('HADOOP_HOME'))
def save_parquet(df, path):
    if NATIVE_WRITE:
        df.write.mode('overwrite').parquet(path)
    else:
        import shutil; shutil.rmtree(path, ignore_errors=True); os.makedirs(path)
        df.toPandas().to_parquet(f'{path}/part-0.parquet', index=False)
print('Spark', spark.version, '| cores =', spark.sparkContext.defaultParallelism)
"""
code(CELL_SPARK)

md(r"""
## 1. ETL với PySpark
### 1.1 Đọc dữ liệu với schema khai báo trước
Không dùng `inferSchema` → Spark không phải quét file 2 lần. Cột `Value` đọc dạng string rồi ép kiểu để bắt các giá trị lỗi (ký tự lạ → null).
""")
code(r"""
base_cols = [StructField('site', IntegerType()), StructField('lon', DoubleType()), StructField('lat', DoubleType())]
tail_cols = [StructField('ind', StringType()), StructField('value_raw', StringType()),
             StructField('unit', StringType()), StructField('source', StringType())]

schema_long  = StructType(base_cols + [StructField('date_raw', StringType())] + tail_cols)
schema_week  = StructType(base_cols + [StructField('year', IntegerType()), StructField('week', IntegerType()),
                                       StructField('date_raw', StringType()), StructField('desc', StringType())] + tail_cols)

rd = lambda f, sc: spark.read.csv(f'{DATA_DIR}/{f}', header=True, schema=sc, quote='"')
weekly_raw = rd('weekly_land.csv',   schema_week)
full_raw   = rd('full_dataset.csv',  schema_long)
ocean_raw  = rd('monthly_ocean.csv', schema_long)

for n, d in [('weekly_land', weekly_raw), ('full_dataset', full_raw), ('monthly_ocean', ocean_raw)]:
    print(f'{n:14s} rows = {d.count():>8,d}  partitions = {d.rdd.getNumPartitions()}')
weekly_raw.show(3, truncate=False)
""")

md(r"""
### 1.1b Khảo sát dữ liệu thô (Data profiling)
Trước khi làm sạch, cần biết: mỗi file có những chỉ số nào, bao nhiêu trạm, khoảng thời gian, đơn vị đo, và nguồn cung cấp.
Toàn bộ phép đếm chạy phân tán bằng Spark (`groupBy` + `agg`), chỉ kết quả nhỏ mới đưa về pandas.
""")
code(r"""
def profile(df, name):
    return (df.groupBy('ind', 'unit').agg(F.count('*').alias('n_rows'), F.countDistinct('site').alias('n_sites'),
                                          F.min('date_raw').alias('date_min_raw'), F.max('date_raw').alias('date_max_raw'),
                                          F.sum(F.col('value_raw').cast('double').isNull().cast('int')).alias('n_invalid'))
              .withColumn('file', F.lit(name)).orderBy(F.desc('n_rows')).toPandas())

prof = pd.concat([profile(weekly_raw, 'weekly_land'), profile(full_raw, 'full_dataset'), profile(ocean_raw, 'monthly_ocean')])
display(prof)
display(full_raw.groupBy('source').agg(F.count('*').alias('n'), F.countDistinct('site').alias('sites')).toPandas())
""")
md(r"""
**Nhận xét cần rút ra từ bảng trên:**
* `weekly_land` là chuỗi thời gian đều đặn nhất (4 chỉ số pH, DO, NH4N, CODMn, đo hàng tuần), nên được dùng làm dữ liệu chính cho dự báo.
* `full_dataset` có nhiều chỉ số hơn (COD, TSS, NO3N, BOD, DIN, DIP...) nhưng các chỉ số phụ chỉ có vài trăm dòng → dùng cho thống kê mô tả và bản đồ, không dùng cho mô hình.
* Cột `n_invalid` cho biết số giá trị không ép được sang số (sẽ bị loại ở bước 1.2).
""")

md(r"""
### 1.2 Chuẩn hóa ngày, kiểu số, đơn vị
Mỗi file dùng một định dạng ngày khác nhau (`yyyy-MM-dd`, `d/M/yyyy`, `M/d/yyyy`) → parse bằng `coalesce` theo thứ tự ưu tiên của từng file.
Tên chỉ số được chuẩn hóa, đơn vị đưa về **mg/l** (µg/l → ×0.001).
""")
code(r"""
def parse_date(c, fmts):
    return F.coalesce(*[F.to_date(F.trim(c), f) for f in fmts])

def standardize(df, fmts):
    v = F.col('value_raw').cast('double')
    unit = F.lower(F.trim('unit'))
    v = (F.when(unit.isin('ug/l', 'µg/l', 'μg/l'), v * 1e-3).otherwise(v))
    return (df.withColumn('date', parse_date(F.col('date_raw'), fmts))
              .withColumn('ind', F.trim('ind'))
              .withColumn('value', v)
              .select('site', 'lon', 'lat', 'date', 'ind', 'value', 'source'))

weekly = standardize(weekly_raw, ['d/M/yyyy'])
full   = standardize(full_raw,   ['yyyy-MM-dd', 'd/M/yyyy', 'M/d/yyyy'])
ocean  = standardize(ocean_raw,  ['M/d/yyyy'])

print('Ngày không parse được (weekly):', weekly.filter(F.col('date').isNull()).count())
print('Value không hợp lệ (weekly):   ', weekly.filter(F.col('value').isNull()).count())
weekly.groupBy('ind').agg(F.count('*').alias('n'), F.min('date').alias('from'), F.max('date').alias('to')).show()
""")

md(r"""
### 1.3 Loại nhiễu (Outliers)
Hai lớp lọc:
1. **Miền vật lý hợp lệ** (pH ∈ [0,14], DO ∈ [0,20], nồng độ ≥ 0 …).
2. **IQR theo từng trạm × chỉ số** (`percentile_approx` phân tán): loại giá trị ngoài `[Q1 − 3·IQR, Q3 + 3·IQR]` (hệ số 3 để không loại nhầm các đợt ô nhiễm thật).
""")
code(r"""
PHYS = {'pH': (0, 14), 'DO': (0, 20), 'NH4N': (0, 50), 'CODMn': (0, 100), 'COD': (0, 500),
        'BOD': (0, 200), 'TSSs': (0, 5000), 'NO3N': (0, 100), 'NO2N': (0, 20), 'TP': (0, 20),
        'DIN': (0, 50), 'DIP': (0, 10), 'TPH': (0, 50), 'TEMP': (-5, 45)}

def remove_outliers(df, k=3.0):
    cond = F.lit(False)
    for ind, (lo, hi) in PHYS.items():
        cond = cond | ((F.col('ind') == ind) & F.col('value').between(lo, hi))
    df = df.filter(F.col('value').isNotNull() & F.col('date').isNotNull() & cond)
    q = df.groupBy('site', 'ind').agg(F.percentile_approx('value', [0.25, 0.75], 1000).alias('q'))
    q = q.select('site', 'ind', F.col('q')[0].alias('q1'), F.col('q')[1].alias('q3'))
    df = df.join(F.broadcast(q), ['site', 'ind'])
    iqr = F.col('q3') - F.col('q1')
    return df.filter(F.col('value').between(F.col('q1') - k * iqr, F.col('q3') + k * iqr)).drop('q1', 'q3')

n0 = weekly.count()
weekly_clean = remove_outliers(weekly).cache()
full_clean   = remove_outliers(full).cache()
ocean_clean  = remove_outliers(ocean).cache()
n1 = weekly_clean.count()
print(f'weekly: {n0:,} → {n1:,} dòng (loại {n0-n1:,} = {100*(n0-n1)/n0:.2f}%)')
print('full  :', full_clean.count(), '| ocean:', ocean_clean.count())
""")
code(r"""
# Thống kê số dòng bị loại theo từng chỉ số + so sánh phân bố trước / sau lọc nhiễu
before = weekly.filter(F.col('value').isNotNull()).groupBy('ind').count().withColumnRenamed('count', 'before')
after  = weekly_clean.groupBy('ind').count().withColumnRenamed('count', 'after')
out_tab = before.join(after, 'ind').withColumn('removed', F.col('before') - F.col('after')) \
                .withColumn('removed_%', F.round(100 * F.col('removed') / F.col('before'), 2)).toPandas()
display(out_tab)

cmp = pd.concat([weekly.filter(F.col('value').isNotNull()).sample(0.2, seed=1).select('ind', 'value').toPandas().assign(stage='Trước lọc'),
                 weekly_clean.sample(0.2, seed=1).select('ind', 'value').toPandas().assign(stage='Sau lọc')])
fig = px.box(cmp, x='stage', y='value', facet_col='ind', color='stage', points='outliers',
             title='Phân bố trước và sau khi loại nhiễu (mẫu 20%)', height=450)
fig.update_yaxes(matches=None, showticklabels=True).show()
""")

md(r"""
### 1.4 Pivot sang dạng rộng + lưới tuần đều + xử lý giá trị thiếu
* Gộp về **tuần** (`date_trunc('week')`), trung bình nếu một tuần có nhiều mẫu.
* Tạo **lưới đầy đủ trạm × tuần** (`sequence` + `explode`) để chuỗi thời gian không bị “nhảy cóc”, nhờ đó các biến lag ở bước 3 đúng nghĩa.
* Thiếu giá trị → **forward-fill** theo từng trạm bằng `last(..., ignorenulls=True)` trên Window, **tối đa 4 tuần**; lỗ hổng dài hơn được để trống và loại bỏ.
""")
code(r"""
INDS = ['pH', 'DO', 'NH4N', 'CODMn']
MAX_GAP_WEEKS = 4

wk = (weekly_clean.withColumn('week', F.to_date(F.date_trunc('week', 'date')))
      .groupBy('site', 'week').pivot('ind', INDS).agg(F.avg('value')))

sites = weekly_clean.groupBy('site').agg(F.first('lon').alias('lon'), F.first('lat').alias('lat'))
span = wk.groupBy('site').agg(F.min('week').alias('w0'), F.max('week').alias('w1'))
grid = span.select('site', F.explode(F.expr('sequence(w0, w1, interval 1 week)')).alias('week'))
wide = grid.join(wk, ['site', 'week'], 'left')
print('Tỷ lệ thiếu TRƯỚC ffill (trên lưới tuần đầy đủ):')
wide.select([F.round(F.avg(F.col(c).isNull().cast('int')), 3).alias(c) for c in INDS]).show()

# Phân bố độ dài các khoảng trống (số tuần liên tiếp không có dữ liệu pH) → căn cứ chọn MAX_GAP_WEEKS
wo = Window.partitionBy('site').orderBy('week')
gaps = (wide.withColumn('miss', F.col('pH').isNull().cast('int'))
            .withColumn('grp', F.sum(1 - F.col('miss')).over(wo))
            .filter('miss = 1').groupBy('site', 'grp').count().toPandas())
print(gaps['count'].describe(percentiles=[.5, .75, .9, .95]).round(1))
px.histogram(gaps[gaps['count'] <= 52], x='count', nbins=52, title='Độ dài khoảng trống dữ liệu (tuần)').show()

w = Window.partitionBy('site').orderBy('week').rowsBetween(Window.unboundedPreceding, 0)
for c in INDS:
    last_seen = F.last(F.when(F.col(c).isNotNull(), F.col('week')), ignorenulls=True).over(w)
    filled = F.last(c, ignorenulls=True).over(w)
    wide = wide.withColumn(c, F.when(F.datediff('week', last_seen) <= 7 * MAX_GAP_WEEKS, filled))

wide = wide.join(F.broadcast(sites), 'site')
print('Tỷ lệ thiếu sau ffill:')
wide.select([F.round(F.avg(F.col(c).isNull().cast('int')), 3).alias(c) for c in INDS]).show()
wide = wide.dropna(subset=INDS).cache()
print('Số dòng trạm×tuần đầy đủ:', wide.count(), '| số trạm:', wide.select('site').distinct().count())
""")

md(r"""
### 1.5 Tính chỉ số chất lượng nước WQI
Áp dụng **phương pháp VN_WQI (QĐ 1460/QĐ-TCMT, 2019)** với các thông số sẵn có:

$$WQI = \frac{WQI_I}{100}\times \frac{1}{k}\sum_{i=1}^{k} WQI_{IV,i}$$

* **Nhóm I – pH** (theo QĐ 1460): 6.0–8.5 → 100; 5.5–6 và 8.5–9 → nội suy 50–100; ngoài [5.5, 9] → 10.
* **Nhóm IV – hữu cơ/dinh dưỡng**: DO, CODMn, NH4-N. Do dữ liệu Trung Quốc đo **CODMn** (không có trong bảng của QĐ 1460), các mức ngưỡng q = 100/75/50/25/10 được lấy theo **5 cấp chất lượng I–V của GB 3838-2002**, rồi nội suy tuyến tính như QĐ 1460:

| q | 100 | 75 | 50 | 25 | 10 |
|---|---|---|---|---|---|
| DO (mg/l, ≥) | 7.5 | 6 | 5 | 3 | 2 |
| CODMn (mg/l, ≤) | 2 | 4 | 6 | 10 | 15 |
| NH4-N (mg/l, ≤) | 0.15 | 0.5 | 1.0 | 1.5 | 2.0 |

Nhóm II, III và V (thuốc BVTV, kim loại nặng, coliform) không có trong dữ liệu nên được bỏ qua.

Thang phân loại: 91–100 **Rất tốt** · 76–90 **Tốt** · 51–75 **Trung bình** · 26–50 **Kém** · 10–25 **Ô nhiễm nặng** · <10 **Rất nặng**.
""")
code(r"""
def interp(col, xs, qs, below, above):
    # Nội suy tuyến tính từng đoạn bằng biểu thức Spark (không cần UDF Python → chạy trong JVM, nhanh)
    c = F.col(col)
    e = F.when(c < xs[0], F.lit(float(below)))
    for i in range(len(xs) - 1):
        x0, x1, q0, q1 = xs[i], xs[i + 1], qs[i], qs[i + 1]
        e = e.when(c <= x1, q0 + (q1 - q0) * (c - x0) / (x1 - x0))
    return e.otherwise(F.lit(float(above)))

def add_wqi(df):
    q_ph  = interp('pH', [5.5, 6.0, 8.5, 9.0], [50, 100, 100, 50], 10, 10)
    q_do  = interp('DO', [2, 3, 5, 6, 7.5], [10, 25, 50, 75, 100], 1, 100)
    q_cod = interp('CODMn', [2, 4, 6, 10, 15], [100, 75, 50, 25, 10], 100, 1)
    q_nh4 = interp('NH4N', [0.15, 0.5, 1.0, 1.5, 2.0], [100, 75, 50, 25, 10], 100, 1)
    wqi = q_ph / 100 * (q_do + q_cod + q_nh4) / 3
    cls = (F.when(F.col('WQI') >= 91, '1-Rất tốt').when(F.col('WQI') >= 76, '2-Tốt')
            .when(F.col('WQI') >= 51, '3-Trung bình').when(F.col('WQI') >= 26, '4-Kém')
            .when(F.col('WQI') >= 10, '5-Ô nhiễm nặng').otherwise('6-Rất nặng'))
    return (df.withColumn('q_pH', F.round(q_ph, 2)).withColumn('q_DO', F.round(q_do, 2))
              .withColumn('q_CODMn', F.round(q_cod, 2)).withColumn('q_NH4N', F.round(q_nh4, 2))
              .withColumn('WQI', F.round(wqi, 2)).withColumn('WQI_class', cls))

wide = add_wqi(wide).cache()
wide.groupBy('WQI_class').count().orderBy('WQI_class').show()

# Kiểm tra công thức trên vài ví dụ tay
display(wide.select('site', 'week', *INDS, 'q_pH', 'q_DO', 'q_CODMn', 'q_NH4N', 'WQI', 'WQI_class').limit(8).toPandas())
""")
md(r"""
### 1.6 Phân tích chỉ số thành phần của WQI
Thông số nào kéo WQI xuống? Với mỗi quan trắc có WQI < 51 (Kém trở xuống), tìm chỉ số phụ `q` nhỏ nhất → đó là **thông số giới hạn** (limiting factor).
""")
code(r"""
qcols = ['q_pH', 'q_DO', 'q_CODMn', 'q_NH4N']
lim = (wide.filter('WQI < 51')
          .withColumn('limiting', F.expr("CASE WHEN q_pH = least(q_pH,q_DO,q_CODMn,q_NH4N) THEN 'pH' "
                                         "WHEN q_DO = least(q_pH,q_DO,q_CODMn,q_NH4N) THEN 'DO' "
                                         "WHEN q_CODMn = least(q_pH,q_DO,q_CODMn,q_NH4N) THEN 'CODMn' ELSE 'NH4N' END"))
          .groupBy('limiting').count().toPandas())
fig = px.pie(lim, names='limiting', values='count', title='Thông số giới hạn khi WQI < 51')
fig.show()
qdist = wide.select(*qcols, 'WQI').sample(0.3, seed=2).toPandas().melt(var_name='index', value_name='score')
px.histogram(qdist, x='score', facet_col='index', nbins=40, title='Phân bố các chỉ số phụ q và WQI').show()
save_parquet(wide, f'{OUT_DIR}/weekly_wqi.parquet')
""")

md("## 2. Phân tích thống kê & Dashboard\n### 2.1 Thống kê mô tả (pH, COD, DO, TSS, Nitrat …)")
code(r"""
STAT_INDS = ['pH', 'DO', 'CODMn', 'COD', 'NH4N', 'TSSs', 'NO3N', 'BOD', 'TP', 'DIN', 'DIP']
stats = (full_clean.filter(F.col('ind').isin(STAT_INDS)).groupBy('ind').agg(
            F.count('*').alias('n'), F.countDistinct('site').alias('sites'),
            F.round(F.mean('value'), 3).alias('mean'), F.round(F.stddev('value'), 3).alias('std'),
            F.round(F.min('value'), 3).alias('min'),
            *[F.round(F.percentile_approx('value', p), 3).alias(f'p{int(p*100)}') for p in (0.25, 0.5, 0.75)],
            F.round(F.max('value'), 3).alias('max'))
         .orderBy(F.desc('n')))
stats_pd = stats.toPandas(); stats_pd
""")
code(r"""
# Tương quan giữa các chỉ số (dữ liệu tuần, sông)
corr_pd = wide.select(INDS + ['WQI']).toPandas().corr()
px.imshow(corr_pd, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
          title='Ma trận tương quan các chỉ số').show()
""")

md(r"""
### 2.2 Chuẩn bị dữ liệu tổng hợp cho dashboard
Tất cả phép tổng hợp nặng được làm bằng Spark; chỉ kết quả nhỏ mới được `toPandas()`.
""")
code(r"""
pdf = wide.select('site', 'week', 'lon', 'lat', *INDS, 'WQI', 'WQI_class').toPandas()
pdf['week'] = pd.to_datetime(pdf['week'])
desc = weekly_raw.groupBy('site').agg(F.first('desc').alias('name')).toPandas()
pdf = pdf.merge(desc, on='site', how='left')
pdf['label'] = pdf['site'].astype(str) + ' – ' + pdf['name'].fillna('')

site_agg = (wide.groupBy('site', 'lon', 'lat')
            .agg(F.round(F.avg('WQI'), 1).alias('WQI_mean'), F.round(F.avg('pH'), 2).alias('pH'),
                 F.round(F.avg('CODMn'), 2).alias('CODMn'), F.round(F.avg('DO'), 2).alias('DO'),
                 F.round(F.avg('NH4N'), 3).alias('NH4N'), F.count('*').alias('n_weeks'))
            .toPandas().merge(desc, on='site', how='left'))

ym = (wide.withColumn('year', F.year('week')).withColumn('month', F.month('week'))
      .groupBy('year', 'month').agg(F.avg('WQI').alias('WQI')).toPandas())

# Toàn bộ trạm (sông + biển) để vẽ bản đồ phân bố, kèm loại nguồn
all_sites = (full_clean.withColumn('type', F.when(F.col('source').contains('Marine'), 'Biển').otherwise('Sông/Hồ'))
             .groupBy('site', 'lon', 'lat', 'type').agg(F.count('*').alias('n_obs')).toPandas())

pdf.to_csv(f'{OUT_DIR}/weekly_wqi.csv', index=False)          # dùng được cho Google Looker Studio
site_agg.to_csv(f'{OUT_DIR}/site_summary.csv', index=False)
print(pdf.shape, site_agg.shape, all_sites.shape)
""")

md("### 2.3 Các biểu đồ (Plotly)")
code(r"""
CLASS_COLORS = {'1-Rất tốt': '#1f77b4', '2-Tốt': '#2ca02c', '3-Trung bình': '#e6c800',
                '4-Kém': '#ff7f0e', '5-Ô nhiễm nặng': '#d62728', '6-Rất nặng': '#7b1fa2'}
def wqi_class(v):
    return ('1-Rất tốt' if v >= 91 else '2-Tốt' if v >= 76 else '3-Trung bình' if v >= 51
            else '4-Kém' if v >= 26 else '5-Ô nhiễm nặng' if v >= 10 else '6-Rất nặng')
site_agg['class'] = site_agg['WQI_mean'].apply(wqi_class)

# (a) Bản đồ phân bố chất lượng nước theo trạm
fig_map = px.scatter_map(site_agg, lat='lat', lon='lon', color='class', size='n_weeks',
                            color_discrete_map=CLASS_COLORS, hover_name='name',
                            hover_data=['site', 'WQI_mean', 'pH', 'CODMn', 'DO', 'NH4N'],
                            zoom=3, height=550, map_style='carto-positron',
                            title='WQI trung bình theo trạm quan trắc (sông/hồ)')
fig_map.show()

# (b) Toàn bộ mạng lưới trạm sông + biển
px.scatter_map(all_sites, lat='lat', lon='lon', color='type', zoom=3, height=500,
                  map_style='carto-positron', title='Mạng lưới trạm quan trắc (full dataset)').show()
""")
code(r"""
# (c) Diễn biến theo thời gian – trung bình toàn mạng lưới và 1 số trạm
nat = pdf.groupby('week')[INDS + ['WQI']].mean().reset_index()
fig_ts = go.Figure()
for c in INDS + ['WQI']:
    fig_ts.add_trace(go.Scatter(x=nat['week'], y=nat[c], name=c, visible=(c == 'WQI')))
fig_ts.update_layout(title='Diễn biến trung bình toàn mạng lưới theo tuần', height=450,
    updatemenus=[dict(buttons=[dict(label=c, method='update',
        args=[{'visible': [k == c for k in INDS + ['WQI']]}, {'yaxis': {'title': c}}])
        for c in INDS + ['WQI']], x=1.0, y=1.15)])
fig_ts.show()

# (d) Heatmap năm × tháng của WQI (tính mùa vụ)
fig_hm = px.imshow(ym.pivot(index='year', columns='month', values='WQI'), color_continuous_scale='RdYlGn',
                   aspect='auto', text_auto='.0f', title='WQI trung bình theo năm × tháng')
fig_hm.show()
""")
code(r"""
# (e) So sánh giữa các trạm: 15 trạm tốt nhất & 15 trạm kém nhất
top = site_agg[site_agg.n_weeks > 100].sort_values('WQI_mean')
cmp_sites = pd.concat([top.head(15), top.tail(15)])['site']
sub = pdf[pdf.site.isin(cmp_sites)]
fig_box = px.box(sub, x='label', y='WQI', color='WQI_class', color_discrete_map=CLASS_COLORS,
                 title='Phân bố WQI – 15 trạm kém nhất vs 15 trạm tốt nhất', height=550)
fig_box.update_xaxes(categoryorder='median ascending', tickangle=60).show()

# (f) So sánh theo thời điểm: phân bố chỉ số theo năm
fig_year = px.box(pdf.assign(year=pdf.week.dt.year), x='year', y='CODMn', points=False,
                  title='CODMn theo năm (toàn mạng lưới)')
fig_year.show()

# (g) Tỷ lệ các hạng WQI theo năm
cls_year = pdf.assign(year=pdf.week.dt.year).groupby(['year', 'WQI_class']).size().reset_index(name='n')
cls_year['pct'] = (100 * cls_year.n / cls_year.groupby('year').n.transform('sum')).round(2)
fig_cls = px.bar(cls_year, x='year', y='pct', color='WQI_class', color_discrete_map=CLASS_COLORS,
                 hover_data=['n'], labels={'pct': '%'}, title='Cơ cấu hạng WQI theo năm (%)')
fig_cls.show()

# (h) Sông vs biển: pH và DO
cmp_ls = (full_clean.filter(F.col('ind').isin('pH', 'DO'))
          .withColumn('type', F.when(F.col('source').contains('Marine'), 'Biển').otherwise('Sông/Hồ'))
          .sample(0.3, seed=1).select('ind', 'type', 'value').toPandas())
px.violin(cmp_ls, x='ind', y='value', color='type', box=True, title='pH & DO: sông/hồ vs biển').show()
""")
md(r"""
### 2.3b Xu hướng dài hạn theo trạm
Hệ số góc hồi quy tuyến tính WQI theo thời gian (đơn vị: điểm WQI/năm), tính phân tán cho từng trạm bằng `regr_slope` của Spark SQL.
Trạm có hệ số dương → chất lượng nước đang cải thiện; âm → đang xấu đi.
""")
code(r"""
trend = (wide.withColumn('t_year', F.datediff('week', F.lit('2007-01-01')) / 365.25)
             .groupBy('site', 'lon', 'lat')
             .agg(F.expr('regr_slope(WQI, t_year)').alias('slope_WQI'), F.expr('regr_r2(WQI, t_year)').alias('r2'),
                  F.expr('regr_slope(CODMn, t_year)').alias('slope_CODMn'),
                  F.expr('regr_slope(NH4N, t_year)').alias('slope_NH4N'), F.count('*').alias('n'))
             .filter('n >= 104').toPandas().merge(desc, on='site', how='left'))
print('Trạm cải thiện (slope>0):', (trend.slope_WQI > 0).sum(), '| xấu đi:', (trend.slope_WQI < 0).sum())
t10 = pd.concat([trend.nsmallest(10, 'slope_WQI'), trend.nlargest(10, 'slope_WQI')])
t10 = t10.drop_duplicates('site').sort_values('slope_WQI').assign(name=lambda d: d.site.astype(str) + ' – ' + d.name.fillna(''))
px.bar(t10, x='slope_WQI', y='name', orientation='h',
       color='slope_WQI', color_continuous_scale='RdYlGn', title='10 trạm xấu đi nhanh nhất & 10 trạm cải thiện nhanh nhất (WQI/năm)',
       height=600).show()
fig_trend = px.scatter_map(trend, lat='lat', lon='lon', color='slope_WQI', color_continuous_scale='RdYlGn',
                              range_color=[-3, 3], hover_name='name', zoom=3, height=500, map_style='carto-positron',
                              title='Bản đồ xu hướng WQI (xanh = cải thiện)')
fig_trend.show()

# Mùa vụ: phân bố theo tháng của từng chỉ số
mon = pdf.assign(month=pdf.week.dt.month).sample(frac=0.3, random_state=1).melt(id_vars='month', value_vars=INDS + ['WQI'])
fig_mon = px.box(mon, x='month', y='value', facet_col='variable', facet_col_wrap=3, points=False, height=650,
                 title='Tính mùa vụ: phân bố các chỉ số theo tháng')
fig_mon.update_yaxes(matches=None, showticklabels=True).show()
""")

code(r"""
# Xuất dashboard tĩnh tương tác (1 file HTML) để nộp / mở không cần Colab
with open(f'{OUT_DIR}/dashboard_static.html', 'w', encoding='utf-8') as f:
    for fig in [fig_map, fig_ts, fig_hm, fig_box, fig_year, fig_cls, fig_trend, fig_mon]:
        f.write(fig.to_html(full_html=False, include_plotlyjs='cdn'))
print('Saved', f'{OUT_DIR}/dashboard_static.html')
""")

md(r"""
### 2.4 Dashboard tương tác với Dash
Chọn trạm và chỉ số → biểu đồ thời gian, bản đồ (trạm đang chọn được tô đậm) và so sánh với trung bình mạng lưới cập nhật đồng thời.
Click một trạm trên bản đồ cũng sẽ chọn trạm đó.
""")
code(r"""
from dash import Dash, dcc, html, Input, Output

app = Dash(__name__)
site_opts = [{'label': l, 'value': int(s)} for s, l in pdf[['site', 'label']].drop_duplicates().values]
app.layout = html.Div(style={'fontFamily': 'Arial'}, children=[
    html.H2('Dashboard chất lượng nước – China Water Monitoring'),
    html.Div([
        html.Div([html.Label('Trạm'), dcc.Dropdown(site_opts, value=int(top.site.iloc[0]), id='site')],
                 style={'width': '48%', 'display': 'inline-block'}),
        html.Div([html.Label('Chỉ số'), dcc.Dropdown(INDS + ['WQI'], value='WQI', id='ind')],
                 style={'width': '25%', 'display': 'inline-block', 'marginLeft': '2%'}),
        html.Div([html.Label('Năm'), dcc.RangeSlider(2007, 2018, 1, value=[2007, 2018], id='yr',
                  marks={y: str(y) for y in range(2007, 2019)})],
                 style={'width': '100%', 'marginTop': '10px'}),
    ]),
    html.Div(id='kpi', style={'fontSize': '18px', 'margin': '10px 0'}),
    html.Div([dcc.Graph(id='ts', style={'width': '58%', 'display': 'inline-block'}),
              dcc.Graph(id='map', style={'width': '40%', 'display': 'inline-block'})]),
    dcc.Graph(id='season'),
])

@app.callback(Output('site', 'value'), Input('map', 'clickData'), prevent_initial_call=True)
def pick(click):
    return click['points'][0]['customdata'][0]

@app.callback(Output('ts', 'figure'), Output('map', 'figure'), Output('season', 'figure'), Output('kpi', 'children'),
              Input('site', 'value'), Input('ind', 'value'), Input('yr', 'value'))
def update(site, ind, yr):
    d = pdf[(pdf.week.dt.year >= yr[0]) & (pdf.week.dt.year <= yr[1])]
    s = d[d.site == site]
    ts = go.Figure([go.Scatter(x=s.week, y=s[ind], name=f'Trạm {site}'),
                    go.Scatter(x=nat.week, y=nat[ind], name='TB mạng lưới', line=dict(dash='dot'))])
    ts.update_layout(title=f'{ind} theo thời gian', height=420, xaxis_range=[f'{yr[0]}-01-01', f'{yr[1]}-12-31'])
    agg = d.groupby(['site', 'lat', 'lon'])[ind].mean().reset_index()
    mp = px.scatter_map(agg, lat='lat', lon='lon', color=ind, custom_data=['site'], zoom=2.5, height=420,
                           color_continuous_scale='RdYlGn' if ind in ('WQI', 'DO') else 'RdYlGn_r',
                           map_style='carto-positron')
    sel = agg[agg.site == site]
    mp.add_trace(go.Scattermap(lat=sel.lat, lon=sel.lon, marker=dict(size=18, color='black'),
                                  name='Đang chọn', hoverinfo='skip'))
    mp.update_layout(margin=dict(l=0, r=0, t=30, b=0), title='Bản đồ (click để chọn trạm)', showlegend=False)
    se = s.assign(month=s.week.dt.month).groupby('month')[ind].agg(['mean', 'std']).reset_index()
    sea = px.bar(se, x='month', y='mean', error_y='std', title=f'{ind} trung bình theo tháng – trạm {site}')
    kpi = (f"Số tuần: {len(s)} | WQI TB: {s.WQI.mean():.1f} | pH TB: {s.pH.mean():.2f} | "
           f"CODMn TB: {s.CODMn.mean():.2f} | Hạng phổ biến: {s.WQI_class.mode().iat[0] if len(s) else '-'}")
    return ts, mp, sea, kpi

app.run(jupyter_mode='inline' if IN_COLAB else 'external', port=8050)   # hoặc jupyter_mode='external' để mở tab riêng
""")

md(r"""
## 3. Xây dựng mô hình dự báo
**Bài toán:** dự báo giá trị **tuần kế tiếp (t+1)** của **pH, COD (CODMn), WQI** từ lịch sử của chính trạm đó.

### 3.1 Feature engineering bằng Spark Window
* Lag 1–4 tuần của 5 biến (pH, DO, NH4N, CODMn, WQI).
* Trung bình & độ lệch chuẩn trượt 4 và 12 tuần.
* Mùa vụ: `sin/cos(tuần trong năm)`; vị trí: `lat`, `lon`.
* Target: `lead(x, 1)`. Chỉ giữ dòng mà tuần t+1 liền kề (lưới đều nên tự đảm bảo).
""")
code(r"""
VARS = INDS + ['WQI']
TARGETS = ['pH', 'CODMn', 'WQI']
ws = Window.partitionBy('site').orderBy('week')
feat = wide
for c in VARS:
    for k in range(1, 5):
        feat = feat.withColumn(f'{c}_lag{k}', F.lag(c, k).over(ws))
    for n in (4, 12):
        r = ws.rowsBetween(-(n - 1), 0)
        feat = (feat.withColumn(f'{c}_ma{n}', F.avg(c).over(r))
                    .withColumn(f'{c}_sd{n}', F.stddev(c).over(r)))
for t in TARGETS:
    feat = feat.withColumn(f'y_{t}', F.lead(t, 1).over(ws))
woy = F.weekofyear('week')
feat = (feat.withColumn('woy_sin', F.sin(2 * np.pi * woy / 52.0))
            .withColumn('woy_cos', F.cos(2 * np.pi * woy / 52.0)))

FEATURES = (VARS + [f'{c}_lag{k}' for c in VARS for k in range(1, 5)]
            + [f'{c}_{s}{n}' for c in VARS for s in ('ma', 'sd') for n in (4, 12)]
            + ['woy_sin', 'woy_cos', 'lat', 'lon'])
feat = feat.dropna(subset=FEATURES + [f'y_{t}' for t in TARGETS]).cache()
print('Số mẫu:', feat.count(), '| số đặc trưng:', len(FEATURES))
""")

md(r"""
### 3.2 Chia Train / Validation / Test **theo thời gian**
Không chia ngẫu nhiên (sẽ rò rỉ thông tin tương lai).
* **Test:** ~20% tuần cuối cùng.
* **Validation** (để chọn siêu tham số): ~15% cuối của phần train.
""")
code(r"""
q = feat.select(F.percentile_approx(F.unix_timestamp(F.col('week').cast('timestamp')), [0.68, 0.8]).alias('q')).first()['q']
VAL_START, TEST_START = [pd.Timestamp(x, unit='s').normalize() for x in q]
train = feat.filter(F.col('week') < F.lit(VAL_START.date())).cache()
val   = feat.filter((F.col('week') >= F.lit(VAL_START.date())) & (F.col('week') < F.lit(TEST_START.date()))).cache()
test  = feat.filter(F.col('week') >= F.lit(TEST_START.date())).cache()
trainval = train.unionByName(val).cache()
print(f'train < {VAL_START.date()} ≤ val < {TEST_START.date()} ≤ test')
print('train', train.count(), '| val', val.count(), '| test', test.count())
""")

md(r"""
### 3.3 Baseline (Persistence) & mô hình Học máy với Spark MLlib (Random Forest, GBT)
Baseline: `ŷ(t+1) = y(t)`. Một mô hình tốt phải vượt qua baseline này.
Chọn siêu tham số bằng grid search trên tập validation theo thời gian, rồi huấn luyện lại trên train+val.
""")
code(r"""
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import itertools

assembler = VectorAssembler(inputCols=FEATURES, outputCol='features')
tr_v, va_v, tv_v, te_v = [assembler.transform(d).cache() for d in (train, val, trainval, test)]

def metrics(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=mean_squared_error(y, p) ** 0.5, R2=r2_score(y, p))

results, preds = [], {}   # preds[(target, model)] = DataFrame site, week, y, yhat
test_keys = test.select('site', 'week', *[f'y_{t}' for t in TARGETS], *TARGETS).toPandas()

for t in TARGETS:
    m = metrics(test_keys[f'y_{t}'], test_keys[t])
    results.append(dict(target=t, model='Persistence', **m))
    preds[(t, 'Persistence')] = test_keys[['site', 'week']].assign(y=test_keys[f'y_{t}'], yhat=test_keys[t])

GRIDS = {
    'RF (Spark)':  (lambda p, t: RandomForestRegressor(labelCol=f'y_{t}', seed=42, subsamplingRate=0.8, **p),
                    {'numTrees': [100, 200], 'maxDepth': [8, 12]}),
    'GBT (Spark)': (lambda p, t: GBTRegressor(labelCol=f'y_{t}', seed=42, stepSize=0.1, **p),
                    {'maxIter': [60, 120], 'maxDepth': [4, 6]}),
}
best_params, grid_log, importances = {}, [], {}
for t in TARGETS:
    ev = RegressionEvaluator(labelCol=f'y_{t}', predictionCol='prediction', metricName='rmse')
    for name, (make, grid) in GRIDS.items():
        t0 = time.time(); best = (1e9, None)
        for combo in itertools.product(*grid.values()):
            p = dict(zip(grid.keys(), combo))
            rmse = ev.evaluate(make(p, t).fit(tr_v).transform(va_v))
            grid_log.append(dict(target=t, model=name, params=str(p), val_RMSE=round(rmse, 4)))
            if rmse < best[0]: best = (rmse, p)
        model = make(best[1], t).fit(tv_v)
        out = model.transform(te_v).select('site', 'week', F.col(f'y_{t}').alias('y'), F.col('prediction').alias('yhat')).toPandas()
        preds[(t, name)] = out; best_params[(t, name)] = best[1]
        results.append(dict(target=t, model=name, **metrics(out.y, out.yhat)))
        print(f'{t:6s} {name:12s} best={best[1]}  val_RMSE={best[0]:.4f}  test={results[-1]}  ({time.time()-t0:.0f}s)')
        importances[(t, name)] = pd.Series(model.featureImportances.toArray(), index=FEATURES)
""")

md("### 3.4 XGBoost (tối ưu tham số với early stopping trên validation)")
code(r"""
from xgboost import XGBRegressor
cols = ['site', 'week'] + FEATURES + [f'y_{t}' for t in TARGETS]
tr_pd, va_pd, te_pd = [d.select(cols).toPandas() for d in (train, val, test)]

for t in TARGETS:
    best = (1e9, None, None)
    for md_, lr in itertools.product([4, 6, 8], [0.03, 0.1]):
        m = XGBRegressor(n_estimators=2000, max_depth=md_, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                         early_stopping_rounds=50, tree_method='hist', random_state=42, n_jobs=-1)
        m.fit(tr_pd[FEATURES], tr_pd[f'y_{t}'], eval_set=[(va_pd[FEATURES], va_pd[f'y_{t}'])], verbose=False)
        if m.best_score < best[0]: best = (m.best_score, dict(max_depth=md_, learning_rate=lr), m.best_iteration)
    p = best[1]
    final = XGBRegressor(n_estimators=best[2] + 1, subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                         random_state=42, n_jobs=-1, **p)
    tv = pd.concat([tr_pd, va_pd])
    final.fit(tv[FEATURES], tv[f'y_{t}'])
    yhat = final.predict(te_pd[FEATURES])
    preds[(t, 'XGBoost')] = te_pd[['site', 'week']].assign(y=te_pd[f'y_{t}'], yhat=yhat)
    best_params[(t, 'XGBoost')] = {**p, 'n_estimators': best[2] + 1}
    results.append(dict(target=t, model='XGBoost', **metrics(te_pd[f'y_{t}'], yhat)))
    print(t, best_params[(t, 'XGBoost')], results[-1])
    importances[(t, 'XGBoost')] = pd.Series(final.feature_importances_, index=FEATURES)
""")

md(r"""
### 3.4b Kết quả tối ưu siêu tham số & mức độ quan trọng của đặc trưng
Bảng dưới liệt kê RMSE trên tập validation của từng tổ hợp tham số đã thử (grid search), giúp chứng minh quá trình huấn luyện có tối ưu tham số.
""")
code(r"""
display(pd.DataFrame(grid_log).pivot_table(index=['model', 'params'], columns='target', values='val_RMSE'))
display(pd.DataFrame([dict(target=k[0], model=k[1], **v) for k, v in best_params.items()]))

fig, ax = plt.subplots(len(TARGETS), 3, figsize=(18, 4 * len(TARGETS)))
for i, t in enumerate(TARGETS):
    for j, mname in enumerate(['RF (Spark)', 'GBT (Spark)', 'XGBoost']):
        importances[(t, mname)].nlargest(12).iloc[::-1].plot.barh(ax=ax[i, j])
        ax[i, j].set_title(f'{t} – {mname}: top 12 đặc trưng')
plt.tight_layout(); plt.show()
""")
md(r"""
**Đọc kết quả:** nếu các biến lag1 / giá trị hiện tại chiếm phần lớn tầm quan trọng → chuỗi có tính quán tính cao (giá trị tuần sau gần tuần này);
nếu các biến rolling (`_ma12`, `_sd12`) và mùa vụ (`woy_sin/cos`) cũng có trọng số đáng kể → mô hình học được xu hướng và chu kỳ, đó là phần giá trị gia tăng so với baseline.
""")

md(r"""
### 3.5 Học sâu: LSTM & GRU với cửa sổ trượt (sliding window)
* Mỗi mẫu = chuỗi **4 tuần liên tiếp** của 1 trạm (7 biến: pH, DO, NH4N, CODMn, WQI, sin/cos tuần) → dự báo đồng thời 3 target tuần kế tiếp (multi-output).
* Chuẩn hóa `MinMaxScaler` **chỉ fit trên train** để không rò rỉ.
* Cửa sổ chỉ được tạo trên các đoạn tuần liên tiếp (lưới đều + không có lỗ).
* Mẫu được gán vào train/val/test theo **tuần của target**, cùng mốc cắt với các mô hình ML.
""")
code(r"""
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler
tf.random.set_seed(42); np.random.seed(42)

WIN = 4   # chọn theo nghiên cứu cửa sổ ở mục 3.6 (val RMSE thấp nhất)
SEQ_VARS = VARS + ['woy_sin', 'woy_cos']
seq_df = (wide.withColumn('woy_sin', F.sin(2 * np.pi * F.weekofyear('week') / 52.0))
              .withColumn('woy_cos', F.cos(2 * np.pi * F.weekofyear('week') / 52.0))
              .select('site', 'week', *SEQ_VARS).toPandas().sort_values(['site', 'week']))
seq_df['week'] = pd.to_datetime(seq_df['week'])

x_scaler = MinMaxScaler().fit(seq_df.loc[seq_df.week < VAL_START, SEQ_VARS])
y_scaler = MinMaxScaler().fit(seq_df.loc[seq_df.week < VAL_START, TARGETS])

def make_windows(win):
    # Sliding window: mẫu thứ i dùng tuần [i-win, i-1] để dự báo tuần i.
    # Cửa sổ chỉ được tạo trong một đoạn tuần liên tiếp của cùng một trạm.
    X, Y, META = [], [], []
    for site, g in seq_df.groupby('site'):
        g = g.reset_index(drop=True)
        seg = (g.week.diff().dt.days != 7).cumsum()          # tách đoạn liên tiếp (chênh đúng 7 ngày)
        for _, s in g.groupby(seg):
            if len(s) <= win: continue
            xs, ys = x_scaler.transform(s[SEQ_VARS]), y_scaler.transform(s[TARGETS])
            for i in range(win, len(s)):
                X.append(xs[i - win:i]); Y.append(ys[i]); META.append((site, s.week.iloc[i]))
    META = pd.DataFrame(META, columns=['site', 'week'])
    masks = ((META.week < VAL_START).values, ((META.week >= VAL_START) & (META.week < TEST_START)).values,
             (META.week >= TEST_START).values)
    return np.asarray(X, dtype='float32'), np.asarray(Y, dtype='float32'), META, masks

X, Y, META, (m_tr, m_va, m_te) = make_windows(WIN)
print('X', X.shape, '(mẫu, tuần, biến) | train', m_tr.sum(), 'val', m_va.sum(), 'test', m_te.sum())
""")
code(r"""
def build_rnn(cell='LSTM', units=64, win=WIN):
    # Kiến trúc: 2 lớp RNN xếp chồng (64 → 32 units) + Dropout 0.2 + Dense 32 (ReLU) + Dense 3 (multi-output)
    L = keras.layers
    def rnn(n, seq):
        if cell == 'BiLSTM': return L.Bidirectional(L.LSTM(n, return_sequences=seq))
        return (L.LSTM if cell == 'LSTM' else L.GRU)(n, return_sequences=seq)
    m = keras.Sequential([L.Input((win, len(SEQ_VARS))),
                          rnn(units, True), L.Dropout(0.2),
                          rnn(units // 2, False), L.Dropout(0.2),
                          L.Dense(32, activation='relu'), L.Dense(len(TARGETS))])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse', metrics=['mae'])
    return m

histories = {}
for cell in ['LSTM', 'GRU', 'BiLSTM']:
    model = build_rnn(cell)
    if cell == 'LSTM': model.summary()
    cb = [keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5)]
    h = model.fit(X[m_tr], Y[m_tr], validation_data=(X[m_va], Y[m_va]), epochs=100, batch_size=256,
                  callbacks=cb, verbose=0)
    histories[cell] = h.history
    yhat = y_scaler.inverse_transform(model.predict(X[m_te], verbose=0))
    ytrue = y_scaler.inverse_transform(Y[m_te])
    for j, t in enumerate(TARGETS):
        preds[(t, cell)] = META[m_te].reset_index(drop=True).assign(y=ytrue[:, j], yhat=yhat[:, j])
        results.append(dict(target=t, model=cell, **metrics(ytrue[:, j], yhat[:, j])))
    print(cell, 'epochs =', len(h.history['loss']), [r for r in results if r['model'] == cell])

fig, ax = plt.subplots(1, 3, figsize=(18, 3.5))
for i, (k, h) in enumerate(histories.items()):
    ax[i].plot(h['loss'], label='train'); ax[i].plot(h['val_loss'], label='val'); ax[i].set_title(f'{k} loss (MSE)'); ax[i].legend()
plt.show()
""")

md(r"""
### 3.6 Thử nghiệm kích thước cửa sổ trượt (window size)
Theo gợi ý của đề: độ dài cửa sổ ảnh hưởng lớn đến LSTM. Cửa sổ ngắn → thiếu ngữ cảnh mùa vụ; cửa sổ dài → ít mẫu hơn (vì cần đoạn liên tục dài) và dễ overfit.
Thử `WIN ∈ {4, 8, 12, 24, 52}` với LSTM, so sánh RMSE trên **validation** (không dùng test để chọn).
""")
code(r"""
win_rows = []
for win in [4, 8, 12, 24, 52]:
    Xw, Yw, Mw, (tr_, va_, te_) = make_windows(win)
    mdl = build_rnn('LSTM', win=win)
    h = mdl.fit(Xw[tr_], Yw[tr_], validation_data=(Xw[va_], Yw[va_]), epochs=60, batch_size=256, verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)])
    pv = y_scaler.inverse_transform(mdl.predict(Xw[va_], verbose=0)); tv_ = y_scaler.inverse_transform(Yw[va_])
    row = dict(window=win, n_train=int(tr_.sum()), epochs=len(h.history['loss']))
    row.update({f'val_RMSE_{t}': mean_squared_error(tv_[:, j], pv[:, j]) ** 0.5 for j, t in enumerate(TARGETS)})
    win_rows.append(row); print(row)
win_df = pd.DataFrame(win_rows); display(win_df.round(4))
px.line(win_df.melt(id_vars='window', value_vars=[f'val_RMSE_{t}' for t in TARGETS]), x='window', y='value',
        color='variable', markers=True, facet_col='variable', title='RMSE validation theo kích thước cửa sổ (LSTM)') \
  .update_yaxes(matches=None, showticklabels=True).show()
""")

md(r"""
## 4. Kiểm chứng & so sánh mô hình
### 4.1 Bảng so sánh MAE, RMSE, R² trên tập test
""")
code(r"""
res = pd.DataFrame(results).drop_duplicates(['target', 'model'], keep='last')
res_tab = res.pivot(index='model', columns='target', values=['MAE', 'RMSE', 'R2']).round(4)
order = ['Persistence', 'RF (Spark)', 'GBT (Spark)', 'XGBoost', 'LSTM', 'GRU', 'BiLSTM']
res_tab = res_tab.reindex([o for o in order if o in res_tab.index])
res_tab.to_csv(f'{OUT_DIR}/model_results.csv')
display(res_tab.style.highlight_min(subset=[c for c in res_tab.columns if c[0] != 'R2'], color='#c6efce')
                     .highlight_max(subset=[c for c in res_tab.columns if c[0] == 'R2'], color='#c6efce'))
best_model = res.loc[res.groupby('target')['RMSE'].idxmin()].set_index('target')['model'].to_dict()
print('Mô hình tốt nhất theo RMSE:', best_model)
# Mức cải thiện so với baseline Persistence (%) – cho biết mô hình học được thêm bao nhiêu so với "tuần sau = tuần này"
base = res[res.model == 'Persistence'].set_index('target')['RMSE']
res['RMSE_gain_vs_persistence_%'] = (100 * (1 - res.RMSE / res.target.map(base))).round(2)
display(res.pivot(index='model', columns='target', values='RMSE_gain_vs_persistence_%').reindex([o for o in order if o in res.model.values]))
px.bar(res, x='model', y='RMSE', color='model', facet_col='target', title='RMSE trên tập test',
       category_orders={'model': order}).update_yaxes(matches=None, showticklabels=True).show()
""")

md("### 4.2 Actual vs Predicted trên tập test")
code(r"""
# Scatter y = x cho mô hình tốt nhất của từng chỉ số
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for i, t in enumerate(TARGETS):
    d = preds[(t, best_model[t])]
    ax[i].scatter(d.y, d.yhat, s=3, alpha=0.3)
    lo, hi = np.percentile(d.y, [0.5, 99.5]); ax[i].plot([lo, hi], [lo, hi], 'r--')
    ax[i].set_xlim(lo, hi); ax[i].set_ylim(lo, hi)
    ax[i].set_title(f'{t} – {best_model[t]}  (R²={r2_score(d.y, d.yhat):.3f})'); ax[i].set_xlabel('Actual'); ax[i].set_ylabel('Predicted')
plt.tight_layout(); plt.show()

# Chuỗi thời gian Actual vs Predicted cho 3 trạm có nhiều tuần test nhất
show_sites = preds[('WQI', 'XGBoost')].site.value_counts().index[:3]
models_to_plot = ['XGBoost', 'RF (Spark)', 'LSTM']
for t in TARGETS:
    fig, ax = plt.subplots(1, 3, figsize=(18, 3.6), sharey=False)
    for i, s in enumerate(show_sites):
        a = preds[(t, 'XGBoost')].query('site == @s').sort_values('week')
        ax[i].plot(pd.to_datetime(a.week), a.y, 'k-', lw=2, label='Actual')
        for mname in models_to_plot:
            p = preds[(t, mname)].query('site == @s').sort_values('week')
            ax[i].plot(pd.to_datetime(p.week), p.yhat, lw=1, label=mname)
        ax[i].set_title(f'{t} – trạm {s}'); ax[i].tick_params(axis='x', rotation=30)
    ax[0].legend(); plt.tight_layout(); plt.show()
""")

md(r"""
### 4.2b Phân tích sai số (residual analysis)
* Phân bố phần dư `y − ŷ`: lệch tâm → mô hình có bias; đuôi dày → có các đợt biến động bất thường khó dự báo.
* Sai số theo **hạng WQI thực tế**: mô hình thường dự báo kém hơn ở các mức ô nhiễm hiếm gặp.
* Phân bố **RMSE theo từng trạm**: mô hình có tốt đều trên mọi trạm hay chỉ tốt ở trạm ổn định.
""")
code(r"""
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
for i, t in enumerate(TARGETS):
    d = preds[(t, best_model[t])]; r = d.y - d.yhat
    ax[i].hist(r, bins=80, range=tuple(np.percentile(r, [0.5, 99.5])))
    ax[i].axvline(0, color='r', ls='--'); ax[i].set_title(f'Phần dư {t} – {best_model[t]} (mean={r.mean():.3f})')
plt.tight_layout(); plt.show()

# Sai số theo hạng WQI thực tế
d = preds[('WQI', best_model['WQI'])].assign(cls=lambda x: x.y.apply(wqi_class))
err_cls = d.groupby('cls').apply(lambda g: pd.Series(dict(n=len(g), MAE=mean_absolute_error(g.y, g.yhat),
                                                          bias=(g.yhat - g.y).mean()))).round(3)
display(err_cls)

# Độ chính xác phân hạng: hạng dự báo có trùng hạng thực tế không?
d['cls_hat'] = d.yhat.apply(wqi_class)
print('Độ chính xác phân hạng WQI (dựa trên giá trị dự báo):', round((d.cls == d.cls_hat).mean(), 4))
display(pd.crosstab(d.cls, d.cls_hat, normalize='index').round(3))

# RMSE theo trạm
site_err = (pd.concat([preds[(t, best_model[t])].assign(target=t) for t in TARGETS])
            .groupby(['target', 'site']).apply(lambda g: mean_squared_error(g.y, g.yhat) ** 0.5).rename('RMSE').reset_index())
px.box(site_err, x='target', y='RMSE', points='all', facet_col='target', title='Phân bố RMSE theo từng trạm (mô hình tốt nhất)') \
  .update_xaxes(matches=None).update_yaxes(matches=None, showticklabels=True).show()
""")

md(r"""
### 4.3 Cross-validation theo thời gian (Expanding window, 4 folds) – kiểm tra độ ổn định của XGBoost
""")
code(r"""
from sklearn.model_selection import TimeSeriesSplit
all_pd = pd.concat([tr_pd, va_pd, te_pd]).sort_values('week').reset_index(drop=True)
weeks = np.sort(all_pd.week.unique())
cv_rows = []
for fold, (tr_w, te_w) in enumerate(TimeSeriesSplit(n_splits=4).split(weeks)):
    trm, tem = all_pd.week.isin(weeks[tr_w]), all_pd.week.isin(weeks[te_w])
    for t in TARGETS:
        p = best_params[(t, 'XGBoost')]
        m = XGBRegressor(subsample=0.8, colsample_bytree=0.8, tree_method='hist', random_state=42, n_jobs=-1, **p)
        m.fit(all_pd.loc[trm, FEATURES], all_pd.loc[trm, f'y_{t}'])
        cv_rows.append(dict(fold=fold + 1, target=t, test_from=str(weeks[te_w][0])[:10],
                            **metrics(all_pd.loc[tem, f'y_{t}'], m.predict(all_pd.loc[tem, FEATURES]))))
cv = pd.DataFrame(cv_rows)
display(cv.round(4))
display(cv.groupby('target')[['MAE', 'RMSE', 'R2']].agg(['mean', 'std']).round(4))
""")

md(r"""
### 4.4 Lưu kết quả
Lưu mọi kết quả cần cho báo cáo ra `OUT_DIR/results.pkl` để notebook **Summary** đọc lại mà không phải chạy lại phần 1–4.
Benchmark Spark (điểm cộng) nằm ở notebook riêng `HackData1_Spark_Benchmark.ipynb`.
""")
code(r"""
import pickle
results_bundle = dict(n0=n0, n1=n1, pdf=pdf, site_agg=site_agg, lim=lim, trend=trend, out_tab=out_tab,
                      res=res, res_tab=res_tab, best_model=best_model, best_params=best_params,
                      grid_log=pd.DataFrame(grid_log), win_df=win_df, cv=cv, preds=preds,
                      split=dict(VAL_START=VAL_START, TEST_START=TEST_START))
with open(f'{OUT_DIR}/results.pkl', 'wb') as f:
    pickle.dump(results_bundle, f)
print('Saved', f'{OUT_DIR}/results.pkl', '|', ', '.join(results_bundle))
""")

def _cut(start_marker, end_marker):
    src = next(c["source"] for c in cells if c["cell_type"] == "code" and start_marker in c["source"])
    return src[src.index(start_marker):src.index(end_marker)].rstrip()
ETL_DEFS = "\n\n".join([
    _cut("base_cols = ", "rd = lambda"),
    _cut("def parse_date", "weekly = standardize("),
    _cut("PHYS = ", "n0 = weekly.count()"),
    "INDS = ['pH', 'DO', 'NH4N', 'CODMn']",
    _cut("def interp", "wide = add_wqi(wide)"),
])
BENCH_CODE = r"""
# Chuẩn bị bản Parquet của dữ liệu nguồn (chỉ khi Spark đọc được Parquet trên máy này)
if NATIVE_WRITE:
    rd = lambda f, sc: spark.read.csv(f'{DATA_DIR}/{f}', header=True, schema=sc, quote='"')
    rd('full_dataset.csv', schema_long).write.mode('overwrite').parquet(f'{WORK_DIR}/full_raw.parquet')
    rd('weekly_land.csv', schema_week).write.mode('overwrite').parquet(f'{WORK_DIR}/weekly_raw.parquet')

def etl_job(sp, fmt='csv', use_cache=False):
    if fmt == 'csv':
        a = sp.read.csv(f'{DATA_DIR}/full_dataset.csv', header=True, schema=schema_long)
        b = sp.read.csv(f'{DATA_DIR}/weekly_land.csv', header=True, schema=schema_week)
    else:
        a = sp.read.parquet(f'{WORK_DIR}/full_raw.parquet'); b = sp.read.parquet(f'{WORK_DIR}/weekly_raw.parquet')
    a = standardize(a, ['yyyy-MM-dd', 'd/M/yyyy', 'M/d/yyyy']); b = standardize(b, ['d/M/yyyy'])
    df = remove_outliers(a.unionByName(b))
    if use_cache: df = df.cache()
    pv = (df.withColumn('week', F.to_date(F.date_trunc('week', 'date')))
            .groupBy('site', 'week').pivot('ind', INDS).agg(F.avg('value')).dropna(subset=INDS))
    out1 = add_wqi(pv).groupBy('site').agg(F.avg('WQI')).count()
    out2 = df.groupBy('ind').agg(F.percentile_approx('value', 0.5)).count()   # dùng lại df lần 2
    out3 = df.groupBy('site', F.year('date')).agg(F.stddev('value')).count()  # dùng lại df lần 3
    if use_cache: df.unpersist()
    return out1 + out2 + out3

CONFIGS_ALL = [
    dict(name='1 core, 200 partitions (mặc định)', master='local[1]', shuffle=200, mem='4g'),
    dict(name='2 cores, 200 partitions',            master='local[2]', shuffle=200, mem='4g'),
    dict(name='all cores, 200 partitions',          master='local[*]', shuffle=200, mem='4g'),
    dict(name='all cores, 8 partitions',            master='local[*]', shuffle=8,   mem='4g'),
    dict(name='all cores, 4 partitions',            master='local[*]', shuffle=4,   mem='4g'),
    dict(name='all cores, 8 part., 8g + cache',     master='local[*]', shuffle=8,   mem='8g', cache=True),
    dict(name='all cores, 8 part., Parquet',        master='local[*]', shuffle=8,   mem='8g', fmt='parquet'),
    dict(name='all cores, 8 part., Parquet + cache',master='local[*]', shuffle=8,   mem='8g', fmt='parquet', cache=True),
]
# Trên Windows không có winutils/HADOOP_HOME, Spark không liệt kê được thư mục Parquet (lỗi NativeIO$Windows.access0)
# → bỏ qua các cấu hình Parquet. Trên Colab / Linux chạy đủ 8 cấu hình.
CONFIGS = [c for c in CONFIGS_ALL if NATIVE_WRITE or c.get('fmt', 'csv') != 'parquet']
skipped = [c['name'] for c in CONFIGS_ALL if c not in CONFIGS]
if skipped: print('Bỏ qua trên máy này (cần Colab/Linux):', skipped)
spark.stop()
bench = []
for cfg in CONFIGS:
    sp = build_spark(cfg['master'], cfg['mem'], cfg['shuffle'], app='bench')
    times = []
    for _ in range(2):
        t0 = time.time(); etl_job(sp, cfg.get('fmt', 'csv'), cfg.get('cache', False)); times.append(time.time() - t0)
    bench.append(dict(config=cfg['name'], cold_s=round(times[0], 2), warm_s=round(times[1], 2)))
    print(bench[-1]); sp.stop()

bench_pd = pd.DataFrame(bench)
bench_pd['speedup_vs_default'] = (bench_pd.warm_s.iloc[0] / bench_pd.warm_s).round(2)
bench_pd.to_csv(f'{OUT_DIR}/spark_benchmark.csv', index=False)
display(bench_pd)
px.bar(bench_pd, y='config', x='warm_s', orientation='h', text='speedup_vs_default',
       title='Thời gian ETL theo cấu hình Spark (giây, lần chạy thứ 2) – nhãn = hệ số tăng tốc').show()
"""
save_nb("HackData1_WaterQuality.ipynb", protect=True)

# ======================= Notebook 2: Spark benchmark =======================
md(r"""
# HackData 1 – (Điểm cộng) Benchmark cấu hình Spark
Notebook độc lập: chỉ cần dữ liệu CSV gốc, không phụ thuộc notebook chính.

Đo thời gian chạy cùng một pipeline ETL (đọc → chuẩn hóa → loại nhiễu → pivot → WQI → aggregate) với:
* Số core (`local[1]`, `local[2]`, `local[*]`), `spark.sql.shuffle.partitions` (4 / 8 / 200), `driver.memory`.
* Định dạng nguồn: CSV vs Parquet; có/không `cache()` khi dùng lại DataFrame nhiều lần.

Mỗi cấu hình chạy 2 lần, lấy lần thứ 2 (đã “warm-up” JVM), tạo lại SparkSession sau mỗi cấu hình.

> Trên Windows không có `winutils`/`HADOOP_HOME`, hai cấu hình Parquet tự động bị bỏ qua. Chạy trên Colab để có đủ 8 cấu hình.
""")
code(CELL_ENV)
code(CELL_PATHS)
code(CELL_SPARK)
md("## Các hàm ETL dùng chung (giống notebook chính)")
code(ETL_DEFS)
md("## Chạy benchmark")
code(BENCH_CODE)
md(r"""
**Đọc kết quả:** với dữ liệu cỡ vài trăm nghìn dòng, 200 shuffle partitions mặc định tạo quá nhiều task nhỏ (overhead lập lịch) nên giảm còn 4–8 partitions nhanh hơn rõ;
tăng số core giúp song song hóa đọc/lọc; `cache()` có lợi nhất khi cùng một DataFrame được dùng lại nhiều lần (ở đây 3 lần);
Parquet (định dạng cột, có nén và schema) đọc nhanh hơn CSV vì không phải parse văn bản.
""")
save_nb("HackData1_Spark_Benchmark.ipynb")

# ======================= Notebook 3: Summary =======================
md(r"""
# HackData 1 – Tổng kết kết quả cho báo cáo
Đọc `OUT_DIR/results.pkl` (do notebook chính lưu ở mục 4.4) và `OUT_DIR/spark_benchmark.csv` (do notebook benchmark lưu),
rồi in các con số chính để đưa vào báo cáo PDF. Chạy trong vài giây, không cần Spark.
""")
code(CELL_ENV.replace("get_ipython().system('pip -q install pyspark xgboost dash plotly')", "pass"))
code(CELL_PATHS)
code(r"""
import pickle, numpy as np, pandas as pd
from IPython.display import display
pd.set_option('display.width', 200)
R = pickle.load(open(f'{OUT_DIR}/results.pkl', 'rb'))
globals().update(R)          # n0, n1, pdf, site_agg, lim, trend, res, res_tab, best_model, cv, win_df, ...
bench_path = f'{OUT_DIR}/spark_benchmark.csv'
bench_pd = pd.read_csv(bench_path) if os.path.exists(bench_path) else None
print('Đã nạp:', ', '.join(R), '| benchmark:', 'có' if bench_pd is not None else 'chưa có')
""")
code(r"""
print('=== 1. ETL ===')
print(f'weekly_land: {n0:,} dòng → {n1:,} sau lọc nhiễu ({100*(n0-n1)/n0:.2f}% bị loại)')
display(out_tab)
print(f'Lưới trạm×tuần đầy đủ: {len(pdf):,} dòng, {pdf.site.nunique()} trạm, {pdf.week.min().date()} → {pdf.week.max().date()}')
print(f"Chia dữ liệu: train < {split['VAL_START'].date()} ≤ val < {split['TEST_START'].date()} ≤ test")

print('\n=== 2. WQI ===')
print('Cơ cấu hạng (%):'); print((pdf.WQI_class.value_counts(normalize=True).sort_index() * 100).round(2).to_string())
print('\nWQI trung bình theo năm:'); print(pdf.groupby(pdf.week.dt.year).WQI.mean().round(2).to_string())
print('\n5 trạm kém nhất:'); print(site_agg.nsmallest(5, 'WQI_mean')[['site', 'name', 'WQI_mean']].to_string(index=False))
print('\n5 trạm tốt nhất:'); print(site_agg.nlargest(5, 'WQI_mean')[['site', 'name', 'WQI_mean']].to_string(index=False))
print('\nThông số giới hạn khi WQI<51:', dict(zip(lim.limiting, lim['count'])))
print(f'Trạm cải thiện / xấu đi: {(trend.slope_WQI > 0).sum()} / {(trend.slope_WQI < 0).sum()}')
""")
code(r"""
print('=== 3–4. Mô hình (tập test) ===')
display(res_tab)
order = [m for m in ['Persistence', 'RF (Spark)', 'GBT (Spark)', 'XGBoost', 'LSTM', 'GRU', 'BiLSTM'] if m in res.model.values]
base = res[res.model == 'Persistence'].set_index('target')['RMSE']
gain = res.assign(gain=(100 * (1 - res.RMSE / res.target.map(base))).round(2)).pivot(index='model', columns='target', values='gain')
print('% giảm RMSE so với Persistence:'); display(gain.reindex(order))
print('Mô hình tốt nhất theo RMSE:', best_model)
print('Tham số tốt nhất:'); display(pd.DataFrame([dict(target=k[0], model=k[1], **v) for k, v in best_params.items()]))
print('Cửa sổ LSTM tốt nhất theo val RMSE WQI:', int(win_df.loc[win_df.val_RMSE_WQI.idxmin(), 'window']))
display(win_df.round(4))
print('CV 4-fold XGBoost (mean ± std):'); display(cv.groupby('target')[['MAE', 'RMSE', 'R2']].agg(['mean', 'std']).round(4))
""")
code(r"""
print('=== 5. Spark benchmark ===')
if bench_pd is None:
    print('Chưa có spark_benchmark.csv → chạy notebook HackData1_Spark_Benchmark.ipynb trước.')
else:
    display(bench_pd)
    b = bench_pd.loc[bench_pd.warm_s.idxmin()]
    print(f"Nhanh nhất: {b.config} – {b.warm_s}s, nhanh hơn mặc định {b.speedup_vs_default}×")
""")
md(r"""
### Gợi ý nhận xét cho báo cáo
* **ETL:** nêu tỷ lệ outlier từng chỉ số (mục 1.3), lý do chọn ffill tối đa 4 tuần (histogram khoảng trống mục 1.4).
* **WQI:** cơ cấu hạng, thông số giới hạn (thường là NH4N hoặc DO ở sông ô nhiễm), xu hướng theo năm/mùa và bản đồ xu hướng.
* **Mô hình:** so sánh với Persistence (bảng % cải thiện). pH rất ổn định → mọi mô hình chỉ nhỉnh hơn baseline chút ít; CODMn/WQI hưởng lợi từ rolling + mùa vụ. So sánh cây (RF/GBT/XGBoost) với RNN (LSTM/GRU/BiLSTM) và ảnh hưởng của kích thước cửa sổ.
* **Validation:** độ lệch chuẩn RMSE qua 4 fold nhỏ → mô hình ổn định theo thời gian; sai số lớn hơn ở hạng WQI hiếm (mục 4.2b).
* **Spark:** hệ số tăng tốc của cấu hình tốt nhất; giải thích overhead của 200 shuffle partitions với dữ liệu cỡ vài trăm nghìn dòng và lợi ích của Parquet (columnar) + cache khi DataFrame được dùng lại.

Các file trong `OUT_DIR`: `weekly_wqi.parquet/csv`, `site_summary.csv`, `model_results.csv`, `spark_benchmark.csv`, `dashboard_static.html`.
""")

save_nb("HackData1_Summary.ipynb")
