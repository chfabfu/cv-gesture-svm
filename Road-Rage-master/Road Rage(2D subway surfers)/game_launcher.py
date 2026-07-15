"""Road Rage 游戏启动器 — 用于 PyInstaller 打包"""
import os
import sys
import builtins

if getattr(sys, 'frozen', False):
    game_dir = sys._MEIPASS
else:
    game_dir = os.path.dirname(os.path.abspath(__file__))

os.chdir(game_dir)
if game_dir not in sys.path:
    sys.path.insert(0, game_dir)

# 注入 quit 和 exit，因为 runpy 环境中不可用
builtins.quit = lambda: sys.exit(0)
builtins.exit = lambda: sys.exit(0)

import runpy
runpy.run_path(os.path.join(game_dir, 'maingame_total_slow.py'), run_name='__main__')
