import os
import subprocess
import threading
import time

script_dir = os.path.dirname(os.path.abspath(__file__))
python_path = "C:/Users/Lenovo/.conda/envs/hand/python.exe"
game_script = os.path.join(script_dir, "maingame.py")
gesture_script = os.path.join(script_dir, "code (3).py")

print("正在启动游戏...")
game_process = subprocess.Popen([python_path, game_script], cwd=script_dir)

time.sleep(2)  # 等待游戏启动

print("正在启动手势识别...")
gesture_process = subprocess.Popen([python_path, gesture_script], cwd=script_dir)

try:
    while True:
        if game_process.poll() is not None or gesture_process.poll() is not None:
            break
        time.sleep(0.5)
except KeyboardInterrupt:
    print("正在停止程序...")
finally:
    if game_process.poll() is None:
        game_process.terminate()
    if gesture_process.poll() is None:
        gesture_process.terminate()

print("程序已退出")
