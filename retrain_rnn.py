"""Huấn luyện lại LSTM / GRU / BiLSTM với cửa sổ trượt tốt nhất (mặc định 4 tuần, chọn theo RMSE validation ở mục 3.6).

Dùng lại dữ liệu tuần đã làm sạch (output/weekly_wqi.parquet) và đúng mốc chia train/val/test của notebook chính,
nên kết quả so sánh được trực tiếp với các mô hình khác. Ghi đè các dòng LSTM/GRU/BiLSTM trong output/results.pkl
(bản cũ được lưu ở output/results_win12.pkl).

Chạy:  .venv\\Scripts\\python.exe retrain_rnn.py [--win 4]
"""
import argparse, os, pickle, shutil, time
import numpy as np, pandas as pd
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ap = argparse.ArgumentParser(); ap.add_argument('--win', type=int, default=4); args = ap.parse_args()
WIN = args.win
tf.random.set_seed(42); np.random.seed(42)

R = pickle.load(open('output/results.pkl', 'rb'))
VAL_START, TEST_START = R['split']['VAL_START'], R['split']['TEST_START']
VARS = ['pH', 'DO', 'NH4N', 'CODMn', 'WQI']; TARGETS = ['pH', 'CODMn', 'WQI']
SEQ_VARS = VARS + ['woy_sin', 'woy_cos']

seq_df = pd.read_parquet('output/weekly_wqi.parquet', columns=['site', 'week'] + VARS)
seq_df['week'] = pd.to_datetime(seq_df['week'])
woy = seq_df.week.dt.isocalendar().week.astype(float)
seq_df['woy_sin'], seq_df['woy_cos'] = np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52)
seq_df = seq_df.sort_values(['site', 'week'])

x_scaler = MinMaxScaler().fit(seq_df.loc[seq_df.week < VAL_START, SEQ_VARS])
y_scaler = MinMaxScaler().fit(seq_df.loc[seq_df.week < VAL_START, TARGETS])

def make_windows(win):
    X, Y, META = [], [], []
    for site, g in seq_df.groupby('site'):
        g = g.reset_index(drop=True)
        seg = (g.week.diff().dt.days != 7).cumsum()
        for _, s in g.groupby(seg):
            if len(s) <= win: continue
            xs, ys = x_scaler.transform(s[SEQ_VARS]), y_scaler.transform(s[TARGETS])
            for i in range(win, len(s)):
                X.append(xs[i - win:i]); Y.append(ys[i]); META.append((site, s.week.iloc[i]))
    META = pd.DataFrame(META, columns=['site', 'week'])
    m = ((META.week < VAL_START).values, ((META.week >= VAL_START) & (META.week < TEST_START)).values, (META.week >= TEST_START).values)
    return np.asarray(X, 'float32'), np.asarray(Y, 'float32'), META, m

def build_rnn(cell, win, units=64):
    L = keras.layers
    def rnn(n, seq):
        if cell == 'BiLSTM': return L.Bidirectional(L.LSTM(n, return_sequences=seq))
        return (L.LSTM if cell == 'LSTM' else L.GRU)(n, return_sequences=seq)
    m = keras.Sequential([L.Input((win, len(SEQ_VARS))), rnn(units, True), L.Dropout(0.2), rnn(units // 2, False), L.Dropout(0.2),
                          L.Dense(32, activation='relu'), L.Dense(len(TARGETS))])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse')
    return m

X, Y, META, (m_tr, m_va, m_te) = make_windows(WIN)
print(f'WIN={WIN} | X {X.shape} | train {m_tr.sum()} val {m_va.sum()} test {m_te.sum()}')

res, preds = R['res'].copy(), dict(R['preds'])
res = res[~res.model.isin(['LSTM', 'GRU', 'BiLSTM'])]
rows, hist = [], {}
for cell in ['LSTM', 'GRU', 'BiLSTM']:
    t0 = time.time()
    model = build_rnn(cell, WIN)
    h = model.fit(X[m_tr], Y[m_tr], validation_data=(X[m_va], Y[m_va]), epochs=100, batch_size=256, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
                             keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5)])
    hist[cell] = h.history
    yhat = y_scaler.inverse_transform(model.predict(X[m_te], verbose=0)); ytrue = y_scaler.inverse_transform(Y[m_te])
    for j, t in enumerate(TARGETS):
        preds[(t, cell)] = META[m_te].reset_index(drop=True).assign(y=ytrue[:, j], yhat=yhat[:, j])
        rows.append(dict(target=t, model=cell, MAE=mean_absolute_error(ytrue[:, j], yhat[:, j]),
                         RMSE=mean_squared_error(ytrue[:, j], yhat[:, j]) ** 0.5, R2=r2_score(ytrue[:, j], yhat[:, j])))
    print(f'{cell:7s} epochs={len(h.history["loss"]):3d} ({time.time() - t0:.0f}s)',
          ' | '.join(f'{r["target"]}: RMSE {r["RMSE"]:.3f} R2 {r["R2"]:.3f}' for r in rows[-3:]))

res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
base = res[res.model == 'Persistence'].set_index('target')['RMSE']
res['RMSE_gain_vs_persistence_%'] = (100 * (1 - res.RMSE / res.target.map(base))).round(2)
order = ['Persistence', 'RF (Spark)', 'GBT (Spark)', 'XGBoost', 'LSTM', 'GRU', 'BiLSTM']
res_tab = res.pivot(index='model', columns='target', values=['MAE', 'RMSE', 'R2']).round(4).reindex(order)
best_model = res.loc[res.groupby('target')['RMSE'].idxmin()].set_index('target')['model'].to_dict()

if not os.path.exists('output/results_win12.pkl'):
    shutil.copy('output/results.pkl', 'output/results_win12.pkl')
R.update(res=res, res_tab=res_tab, preds=preds, best_model=best_model, rnn_window=WIN, rnn_history=hist)
pickle.dump(R, open('output/results.pkl', 'wb'))
res_tab.to_csv('output/model_results.csv')
print(res_tab.to_string()); print('Mô hình tốt nhất:', best_model)
