import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

steps = [
    "load_data.py",
    "preprocess.py",
    "k_mean.py",
    "evaluation.py",
    "tune_kmean.py",
    "plot_result.py",
]

for step in steps:
    print(f"\n========== กำลังรัน {step} ==========")
    script_path = os.path.join(BASE_DIR, step)
    subprocess.run([sys.executable, script_path], check=True)

print("\nรันครบทุกขั้นตอนสำเร็จ! ตรวจสอบผลลัพธ์ได้ที่โฟลเดอร์ results/ และ figures/")