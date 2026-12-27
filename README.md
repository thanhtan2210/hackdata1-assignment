# HackData 1 — Phân tích và dự báo chỉ số chất lượng nước với PySpark

Bài tập lớn môn **Big Data (CO3138)**, Trường Đại học Bách khoa – ĐHQG TP.HCM.
Nhóm 14 · Phan Thanh Tấn (2213076) · GVHD: Đinh Phúc Hưng.

Dự án xây dựng pipeline ETL bằng PySpark trên dữ liệu quan trắc nước mặt của 149 trạm (Trung Quốc, 2007–2018), tính chỉ số **WQI** theo cấu trúc VN_WQI (QĐ 1460/QĐ-TCMT), dự báo **pH, COD (CODMn) và WQI** tuần kế tiếp bằng mô hình học máy và học sâu, và trực quan hóa kết quả trên dashboard Dash.

## Kết quả chính (tập test, từ 01/05/2016)

| Chỉ số | Mô hình tốt nhất | RMSE | R² | So với Persistence |
|---|---|---|---|---|
| pH | GRU | 0,182 | 0,894 | −11,3 % RMSE |
| CODMn | XGBoost | 0,850 | 0,862 | ngang mốc |
| WQI | GRU | 5,591 | 0,876 | −9,0 % RMSE |

- Phân hạng WQI từ dự báo GRU: **82,4 %** số tuần trên tập test được xếp đúng hạng.
- LSTM / GRU / BiLSTM dùng cửa sổ trượt **4 tuần**, chọn theo RMSE trên validation từ các cửa sổ {4, 8, 12, 24, 52}.
- Tối ưu cấu hình Spark (partition, cache, shuffle partitions) giúp pipeline nhanh hơn tới **2,5 lần** so với cấu hình mặc định.

## Cấu trúc thư mục

```
HackData1_WaterQuality.ipynb      Notebook chính: ETL → WQI → EDA → mô hình → kiểm chứng (lưu output/results.pkl)
HackData1_Spark_Benchmark.ipynb   Benchmark các cấu hình Spark (độc lập)
HackData1_Summary.ipynb           Tổng kết, đọc results.pkl và spark_benchmark.csv
build_notebook.py                 Sinh 3 notebook trên (không ghi đè notebook đã có output, trừ khi --force)
retrain_rnn.py                    Huấn luyện lại LSTM/GRU/BiLSTM với cửa sổ khác (mặc định 4 tuần)
run_notebook.py                   Chạy một notebook bằng nbclient
make_report.py                    Sinh hình cho báo cáo vào prototype/images/
dashboard/                        Dashboard Dash 5 tab (giao diện sáng/tối)
prototype/main.tex                Báo cáo LaTeX (template HCMUT) → main.pdf
output/                           Kết quả: results.pkl, model_results.csv, spark_benchmark.csv, ...
china_data_all/                   Dữ liệu thô (không đưa lên git)
```

## Cài đặt

Yêu cầu Python 3.11 và Java 11 (cho PySpark).

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install pyspark==3.5.* tensorflow xgboost scikit-learn pandas pyarrow matplotlib plotly dash nbformat nbclient
```

Dữ liệu: đặt các file CSV vào `china_data_all/` (ví dụ `weekly_land.csv`). Trên Google Colab, notebook tự mount Google Drive và đọc dữ liệu từ đó.

## Cách chạy

1. **Notebook chính** — mở `HackData1_WaterQuality.ipynb` trên Colab hoặc VS Code và chạy toàn bộ (Run All). Cell cuối lưu `output/results.pkl`.
2. **Benchmark Spark** — `python run_notebook.py HackData1_Spark_Benchmark.ipynb`.
3. **Tổng kết** — chạy `HackData1_Summary.ipynb`.
4. **Huấn luyện lại mạng hồi quy** (tùy chọn) — `python retrain_rnn.py --win 4`. Script cập nhật `output/results.pkl` và giữ bản cũ ở `output/results_win12.pkl`.
5. **Dashboard** — `python dashboard/app.py` rồi mở <http://localhost:8060>. Tham số URL: `?tab=overview|site|compare|model|spark`, `?theme=dark`.
6. **Báo cáo** — `python make_report.py` để sinh hình, sau đó trong `prototype/` chạy `pdflatex main.tex` hai lần.

> **Lưu ý trên Windows:** khi không có `winutils`/`HADOOP_HOME`, Spark không ghi được file. Notebook tự chuyển sang ghi Parquet bằng pyarrow, và benchmark bỏ qua các cấu hình đọc Parquet.

## Phương pháp tóm tắt

- **ETL (PySpark):** chuẩn hóa ngày theo nhiều định dạng, lọc ngoại lai theo ngưỡng vật lý rồi theo IQR (k = 3) cho từng trạm × chỉ tiêu, dựng lưới tuần đều và forward-fill tối đa 4 tuần.
- **WQI:** `WQI = q_pH/100 × trung bình(q_DO, q_CODMn, q_NH4)`, phân 6 hạng từ Rất tốt (≥ 91) đến Rất nặng (< 10).
- **Mô hình:** Persistence (mốc), Random Forest và GBT (Spark MLlib, grid search trên validation), XGBoost (early stopping), LSTM/GRU/BiLSTM đa đầu ra. 69 đặc trưng gồm lag, thống kê trượt, mùa vụ và tọa độ.
- **Kiểm chứng:** chia theo thời gian (train < 22/03/2015 ≤ val < 01/05/2016 ≤ test), cross-validation mở rộng dần, biểu đồ Actual vs Predicted.

## Giấy phép

Phát hành theo [giấy phép MIT](LICENSE).
