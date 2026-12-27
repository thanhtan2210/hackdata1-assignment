"""Chạy toàn bộ notebook local và lưu bản đã chạy (có output) ra output/HackData1_WaterQuality.executed.ipynb.
Dùng: .venv\\Scripts\\python.exe run_notebook.py [notebook.ipynb]
"""
import os, sys, time
import nbformat
from nbclient import NotebookClient

os.environ.setdefault('PYSPARK_PYTHON', sys.executable)
os.environ.setdefault('PYSPARK_DRIVER_PYTHON', sys.executable)
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

src = sys.argv[1] if len(sys.argv) > 1 else 'HackData1_WaterQuality.ipynb'
dst = os.path.join('output', os.path.basename(src).replace('.ipynb', '.executed.ipynb'))
os.makedirs('output', exist_ok=True)
nb = nbformat.read(src, as_version=4)
client = NotebookClient(nb, timeout=None, kernel_name='python3', resources={'metadata': {'path': os.getcwd()}})

t0 = time.time()
try:
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != 'code':
                continue
            t = time.time()
            first = cell.source.strip().splitlines()[0][:70] if cell.source.strip() else ''
            print(f'[{i:02d}] {first} ...', flush=True)
            client.execute_cell(cell, i)
            print(f'     ok ({time.time() - t:.0f}s, total {(time.time() - t0) / 60:.1f} min)', flush=True)
            nbformat.write(nb, dst)
finally:
    nbformat.write(nb, dst)
    print('Saved', dst, flush=True)
