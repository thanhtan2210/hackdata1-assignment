"""Quay video demo dashboard bằng Playwright (dùng Edge có sẵn trên máy) rồi chuyển sang MP4.

Yêu cầu: dashboard đang chạy ở http://127.0.0.1:8060 (python dashboard/app.py),
pip install playwright imageio-ffmpeg, và `playwright install ffmpeg`.
Chạy:  python demo/record_demo.py
"""
import glob, os, shutil, subprocess
import imageio_ffmpeg
from playwright.sync_api import sync_playwright

URL = os.environ.get('DASH_URL', 'http://127.0.0.1:8060/')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dashboard_demo.mp4')
TMP = os.path.join(os.path.dirname(OUT), '_raw')
W, H = 1600, 900

def scroll(page, total, steps=6, wait=700):
    for _ in range(steps):
        page.mouse.wheel(0, total // steps); page.wait_for_timeout(wait)

with sync_playwright() as p:
    browser = p.chromium.launch(channel='msedge', headless=True)
    ctx = browser.new_context(viewport={'width': W, 'height': H}, record_video_dir=TMP, record_video_size={'width': W, 'height': H})
    page = ctx.new_page(); page.set_default_timeout(15000)
    page.goto(URL); page.wait_for_selector('.js-plotly-plot'); page.wait_for_timeout(3500)

    # 1. Tổng quan: KPI, bản đồ, đổi chỉ số, kéo khoảng năm
    page.mouse.move(700, 600); page.wait_for_timeout(1500)
    for ind in ['NH4N', 'DO', 'WQI']:
        page.locator('#ind label', has_text=ind).first.click(); page.wait_for_timeout(2200)
    scroll(page, 1400); page.wait_for_timeout(1500)
    page.mouse.wheel(0, -3000); page.wait_for_timeout(1200)

    # 2. Chi tiết trạm: chọn trạm khác
    page.locator('#tabs .tab', has_text='Chi tiết trạm').click(); page.wait_for_timeout(2500)
    page.locator('#site').click(); page.wait_for_timeout(800)
    page.keyboard.type('Changjiang'); page.wait_for_timeout(1200); page.keyboard.press('Enter'); page.wait_for_timeout(3000)
    scroll(page, 1000); page.wait_for_timeout(1200); page.mouse.wheel(0, -3000); page.wait_for_timeout(800)

    # 3. So sánh trạm
    page.locator('#tabs .tab', has_text='So sánh').click(); page.wait_for_timeout(3000)
    scroll(page, 1200); page.wait_for_timeout(1200); page.mouse.wheel(0, -3000); page.wait_for_timeout(800)

    # 4. Mô hình dự báo: đổi chỉ số, thêm mô hình
    page.locator('#tabs .tab', has_text='Mô hình dự báo').click(); page.wait_for_timeout(3000)
    for t in ['pH', 'CODMn', 'WQI']:
        page.locator('#target label', has_text=t).first.click(); page.wait_for_timeout(2500)
    page.locator('#models').click(); page.wait_for_timeout(700)
    page.keyboard.type('BiLSTM'); page.keyboard.press('Enter'); page.wait_for_timeout(700)
    page.keyboard.press('Escape'); page.wait_for_timeout(2500)
    scroll(page, 1200); page.wait_for_timeout(1500); page.mouse.wheel(0, -3000); page.wait_for_timeout(800)

    # 5. Spark & kiểm chứng
    page.locator('#tabs .tab', has_text='Spark').click(); page.wait_for_timeout(3000)
    scroll(page, 1000); page.wait_for_timeout(1500); page.mouse.wheel(0, -3000); page.wait_for_timeout(800)

    # 6. Giao diện tối
    page.locator('#theme-btn').click(); page.wait_for_timeout(2500)
    page.locator('#tabs .tab', has_text='Tổng quan').click(); page.wait_for_timeout(3500)

    raw = page.video.path(); ctx.close(); browser.close()

subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', raw, '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                '-crf', '23', '-movflags', '+faststart', OUT], check=True)
shutil.rmtree(TMP, ignore_errors=True)
print('Video:', OUT, f'{os.path.getsize(OUT) / 1e6:.1f} MB')
