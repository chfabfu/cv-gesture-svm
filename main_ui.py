"""
main_ui.py — 手势控制与小游戏中心 主界面

本模块是手势控制系统的主要用户界面，基于tkinter构建。
提供手势检测、用户数据管理、小游戏启动等功能。

架构:
  App (主窗口)
  ├── header     — 标题 + 当前用户标签
  ├── toolbar    — 录入/追加/加载/删除 按钮
  ├── left       — 手势检测按钮 + 摄像头画面 + 信息栏
  └── right      — 小游戏卡片

  _PickDialog     — 通用列表选择弹窗（用于加载/追加/删除用户）
  _CollectionWindow — 数据采集窗口（摄像头 + 按键标记手势）

数据流:
  摄像头帧 → GestureDetector.detect → classify (SVM)
  → GestureStateMachine.update → 动作 → pyautogui 执行

主要功能:
  1. 手势检测：启动摄像头，实时识别手势并执行对应动作
  2. 用户管理：录入、追加、加载、删除用户数据
  3. 数据采集：采集手势数据用于训练SVM模型
  4. 小游戏：启动打地鼠和Road Rage游戏

依赖关系:
  - hand.code: GestureController，整合检测和状态机
  - hand.gesture_detector: GestureDetector，手部检测
  - hand.data_manager: 数据管理函数
  - cv2: 摄像头和图像处理
  - pyautogui: 鼠标控制和键盘模拟
  - tkinter: GUI框架
  - PIL: 图像格式转换

使用方式:
    直接运行此文件启动程序：
    python main_ui.py
"""
import os
import sys
import importlib.util
import threading
import tkinter as tk
from tkinter import simpledialog, messagebox

import cv2
import pyautogui
from mediapipe.framework.formats import landmark_pb2
from mediapipe import solutions
from PIL import Image, ImageTk

# 确保项目根目录在 sys.path 中，以便 hand/ 包能被正确导入
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from hand.code import GestureController
from hand.gesture_detector import GestureDetector
from hand.utils import normalize_landmarks
from hand.data_manager import (
    GESTURE_LABELS, GESTURE_KEY_MAP, GESTURE_NAME_TO_IDX,
    create_profile, save_sample, train_model, delete_profile,
    list_profiles, list_all_profiles, get_model_path,
    load_active_profile, save_active_profile,
)

GAME1_DIR = os.path.join(PROJECT_DIR, "dishu_game")
GAME2_DIR = os.path.join(PROJECT_DIR, "Road-Rage-master", "Road Rage(2D subway surfers)")

# ── 深色主题配色常量 ──
# 所有 UI 组件统一使用这些颜色，便于全局换肤
C_BG       = "#1e1e2e"
C_SURFACE  = "#2a2a3c"
C_CARD     = "#313145"
C_BORDER   = "#3e3e55"
C_TEXT     = "#e0e0e0"
C_DIM      = "#8888aa"
C_ACCENT   = "#7c5cfc"
C_GREEN    = "#4ade80"
C_RED      = "#f87171"
C_ORANGE   = "#fb923c"
C_CYAN     = "#22d3ee"
C_YELLOW   = "#facc15"


def _make_btn(parent, text, color, hover_color, cmd, **kw):
    """创建带悬停变色效果的扁平按钮（复用此函数保持 UI 风格统一）"""
    btn = tk.Button(
        parent, text=text, font=("微软雅黑", 11, "bold"),
        bg=color, fg="white", activebackground=hover_color,
        activeforeground="white", bd=0, cursor="hand2",
        relief=tk.FLAT, padx=14, pady=5, command=cmd, **kw,
    )
    btn.bind("<Enter>", lambda e: btn.config(bg=hover_color))
    btn.bind("<Leave>",  lambda e: btn.config(bg=color))
    return btn


def _card_frame(parent, **kw):
    """创建卡片式容器（深色背景 + 细边框，模拟圆角卡片）"""
    return tk.Frame(parent, bg=C_CARD, bd=0, highlightthickness=1,
                    highlightbackground=C_BORDER, **kw)


# 缓存静态样式和连接定义，避免每帧重新创建
_LANDMARK_STYLE = solutions.drawing_styles.get_default_hand_landmarks_style()
_CONNECTION_STYLE = solutions.drawing_styles.get_default_hand_connections_style()
_HAND_CONNECTIONS = solutions.hands.HAND_CONNECTIONS


def draw_landmarks_on_frame(frame, hand_landmarks):
    """Draw hand landmarks on a frame (shared by App and CollectionWindow)."""
    proto = landmark_pb2.NormalizedLandmarkList()
    proto.landmark.extend([
        landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z)
        for lm in hand_landmarks
    ])
    solutions.drawing_utils.draw_landmarks(
        frame, proto, _HAND_CONNECTIONS, _LANDMARK_STYLE, _CONNECTION_STYLE,
    )


def _load_game_module(name, directory, filename="whack_mole.py"):
    """动态加载游戏模块，游戏目录无需 __init__.py"""
    game_file = os.path.join(directory, filename)
    if not os.path.exists(game_file):
        print(f"[警告] 游戏文件不存在: {game_file}")
        return None
    spec = importlib.util.spec_from_file_location(name, game_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 延迟加载游戏模块，首次启动游戏时才加载
game1_module = None


class App(tk.Tk):
    """手势控制与小游戏中心主窗口。

    主要功能：
    - 手势检测：启动摄像头，实时识别手势并执行对应动作
    - 用户管理：录入、追加、加载、删除用户数据
    - 小游戏：启动打地鼠和Road Rage游戏

    属性：
        camera_running: 摄像头是否正在运行
        cap: OpenCV摄像头对象
        gc: GestureController实例
        active_profile: 当前激活的用户名
        active_model_path: 当前激活用户的模型路径

    布局结构：
        header: 标题栏（紫色背景，显示标题和当前用户）
        toolbar: 工具栏（录入、追加、加载、删除按钮）
        content: 内容区
            left: 左侧（手势检测按钮、摄像头画面、信息栏）
            right: 右侧（小游戏卡片）
    """

    def __init__(self):
        """初始化主窗口。

        初始化流程：
        1. 设置窗口属性（标题、大小、背景色）
        2. 初始化摄像头和手势控制器状态
        3. 加载上次使用的用户配置
        4. 构建UI界面
        5. 设置窗口关闭事件处理
        """
        super().__init__()
        self.title("手势控制与小游戏中心")
        self.geometry("1060x740")
        self.configure(bg=C_BG)
        self.resizable(True, True)

        # 摄像头状态
        self.camera_running = False
        self.cap = None  # OpenCV摄像头对象
        self.gc = None  # GestureController实例

        # FPS计算相关
        self.fps_start_time = None
        self.fps_frame_count = 0
        self.current_fps = 0

        # 用户数据管理状态
        self.active_profile = load_active_profile()
        self.active_model_path = None

        # 加载上次使用的用户模型
        if self.active_profile:
            mp = get_model_path(self.active_profile)
            if os.path.exists(mp):
                self.active_model_path = mp
                print(f"[启动] 加载上次用户: {self.active_profile}")
            else:
                print(f"[启动] 上次用户 '{self.active_profile}' 模型不存在")
        else:
            print("[启动] 无已保存用户")

        # 构建UI界面
        self._build_ui()
        self._update_profile_label()

        # 设置窗口关闭事件处理
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ────────────────── UI ──────────────────

    def _build_ui(self):
        # ── header ──
        header = tk.Frame(self, bg=C_ACCENT, height=52)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        tk.Label(
            header, text="✋ 手势控制与小游戏中心",
            font=("微软雅黑", 17, "bold"), bg=C_ACCENT, fg="white"
        ).pack(side=tk.LEFT, padx=20)

        self.profile_badge = tk.Label(
            header, text="当前: 无", font=("微软雅黑", 11),
            bg="#6348e0", fg="#d4ccff", padx=12, pady=2
        )
        self.profile_badge.pack(side=tk.RIGHT, padx=16, pady=10)

        # ── toolbar ──
        toolbar = tk.Frame(self, bg=C_SURFACE, height=46)
        toolbar.pack(fill=tk.X, padx=0, pady=0)
        toolbar.pack_propagate(False)

        inner = tk.Frame(toolbar, bg=C_SURFACE)
        inner.pack(fill=tk.BOTH, expand=True, padx=16, pady=6)

        _make_btn(inner, "＋ 录入", C_GREEN, "#22c55e", self._on_record).pack(side=tk.LEFT, padx=(0, 6))
        _make_btn(inner, "＋ 追加录入", "#3b82f6", "#2563eb", self._on_append).pack(side=tk.LEFT, padx=6)
        _make_btn(inner, "⬆ 加载", C_ORANGE, "#ea580c", self._on_load_profile).pack(side=tk.LEFT, padx=6)
        _make_btn(inner, "✕ 删除", C_RED, "#dc2626", self._on_delete_profile).pack(side=tk.LEFT, padx=6)

        # separator line
        tk.Frame(self, bg=C_BORDER, height=1).pack(fill=tk.X)

        # ── main content ──
        content = tk.Frame(self, bg=C_BG)
        content.pack(fill=tk.BOTH, expand=True, padx=16, pady=12)

        # left: camera area
        left = tk.Frame(content, bg=C_BG)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        # gesture button
        self.gesture_btn = tk.Button(
            left, text="▶  手势检测", font=("微软雅黑", 15, "bold"),
            bg=C_GREEN, fg="white", activebackground="#22c55e",
            activeforeground="white", bd=0, cursor="hand2",
            relief=tk.FLAT, padx=20, pady=8,
            command=self.toggle_gesture
        )
        self.gesture_btn.pack(pady=(0, 10))
        self.gesture_btn.bind("<Enter>", lambda e: self.gesture_btn.config(bg="#22c55e") if not self.camera_running else None)
        self.gesture_btn.bind("<Leave>", lambda e: self.gesture_btn.config(bg=C_GREEN) if not self.camera_running else None)

        # camera card
        cam_card = _card_frame(left)
        cam_card.pack(fill=tk.BOTH, expand=True)

        self.camera_container = tk.Frame(cam_card, bg="#111118")
        self.camera_container.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)

        self.camera_label = tk.Label(
            self.camera_container, text="摄像头未启动",
            font=("微软雅黑", 20), bg="#111118", fg=C_DIM,
            anchor=tk.CENTER
        )
        self.camera_label.pack(fill=tk.BOTH, expand=True)

        # 缓存容器尺寸，避免每帧调用 winfo_width/Height
        self._cam_w = 640
        self._cam_h = 480
        self.camera_container.bind("<Configure>", self._on_cam_resize)

        # info bar under camera
        info_bar = tk.Frame(left, bg=C_BG, height=32)
        info_bar.pack(fill=tk.X, pady=(8, 0))

        self.gesture_info = tk.Label(
            info_bar, text="", font=("微软雅黑", 11),
            bg=C_BG, fg=C_DIM, anchor=tk.W
        )
        self.gesture_info.pack(side=tk.LEFT)

        self.fps_label = tk.Label(
            info_bar, text="", font=("Consolas", 10),
            bg=C_BG, fg=C_DIM, anchor=tk.E
        )
        self.fps_label.pack(side=tk.RIGHT)

        # ── right panel: games ──
        right = _card_frame(content, width=300)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        tk.Label(
            right, text="小游戏", font=("微软雅黑", 18, "bold"),
            bg=C_CARD, fg=C_TEXT
        ).pack(pady=(40, 24))

        # game card 1
        g1 = _card_frame(right)
        g1.pack(fill=tk.X, padx=20, pady=(0, 16))
        tk.Label(g1, text="🐹", font=("Segoe UI Emoji", 28), bg=C_CARD).pack(pady=(16, 4))
        tk.Label(g1, text="打地鼠", font=("微软雅黑", 13, "bold"), bg=C_CARD, fg=C_TEXT).pack()
        _make_btn(g1, "开始游戏", C_ORANGE, "#ea580c", self.run_game1).pack(pady=(10, 16))

        # game card 2 - Road Rage
        g2 = _card_frame(right)
        g2.pack(fill=tk.X, padx=20, pady=(0, 16))
        tk.Label(g2, text="🏎️", font=("Segoe UI Emoji", 28), bg=C_CARD).pack(pady=(16, 4))
        tk.Label(g2, text="Road Rage", font=("微软雅黑", 13, "bold"), bg=C_CARD, fg=C_TEXT).pack()
        tk.Label(g2, text="手势左右控制赛车", font=("微软雅黑", 9), bg=C_CARD, fg=C_DIM).pack()
        _make_btn(g2, "开始游戏", C_CYAN, "#0891b2", self.run_game2).pack(pady=(10, 16))

        # gesture guide at bottom of right panel
        guide = tk.Label(
            right,
            text="握拳→激活  食指左右→控制\nV手势→鼠标  张开→截图",
            font=("微软雅黑", 9), bg=C_CARD, fg=C_DIM,
            justify=tk.CENTER
        )
        guide.pack(side=tk.BOTTOM, pady=16)

    def _on_cam_resize(self, event):
        self._cam_w = event.width
        self._cam_h = event.height

    # ────────────────── gesture control ──────────────────

    def toggle_gesture(self):
        """切换手势检测状态（启动/停止）。

        如果摄像头正在运行，则停止；否则启动。
        """
        if self.camera_running:
            self.stop_gesture()
        else:
            self.start_gesture()

    def _update_profile_label(self):
        """更新当前用户标签显示。

        根据active_profile的状态，更新标签的文本和颜色。
        """
        if self.active_profile:
            self.profile_badge.config(text=f"当前: {self.active_profile}", bg="#6348e0", fg="#d4ccff")
        else:
            self.profile_badge.config(text="当前: 无", bg="#555570", fg="#aaaacc")

    def start_gesture(self):
        """启动手势检测。

        启动流程：
        1. 创建GestureController实例（加载SVM模型）
        2. 打开摄像头
        3. 更新UI状态（按钮、信息栏）
        4. 启动帧循环（_update_frame）

        注意：
        - 如果没有训练好的模型，会提示用户先录入并训练
        - 如果摄像头打开失败，会显示错误信息
        """
        print(f"\n[手势检测] 启动...")
        if self.active_profile:
            print(f"[手势检测] 加载用户模型: {self.active_profile} -> {self.active_model_path}")
        else:
            print(f"[手势检测] 无用户模型，请先录入并训练")

        # 创建手势控制器
        try:
            self.gc = GestureController(ml_model_path=self.active_model_path)
        except Exception as e:
            print(f"[手势检测] 初始化失败: {e}")
            self.gesture_info.config(text=f"初始化失败: {e}", fg=C_RED)
            return

        # 更新信息栏
        if self.active_profile:
            self.gesture_info.config(text=f"已加载模型: {self.active_profile}", fg=C_GREEN)
        else:
            self.gesture_info.config(text="未加载模型，请先录入并训练", fg=C_DIM)

        # 打开摄像头
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cap.isOpened():
            self.gesture_info.config(text="无法打开摄像头", fg=C_RED)
            self.gc.detector.close()
            self.gc = None
            return

        # 更新UI状态
        self.camera_running = True
        self.gesture_btn.config(text="■  停止检测", bg=C_RED, activebackground="#dc2626")
        self.gesture_btn.bind("<Enter>", lambda e: self.gesture_btn.config(bg="#dc2626"))
        self.gesture_btn.bind("<Leave>", lambda e: self.gesture_btn.config(bg=C_RED))

        # 初始化FPS计算
        self.fps_start_time = cv2.getTickCount()
        self.fps_frame_count = 0

        # 启动帧循环
        self._update_frame()

    def stop_gesture(self):
        """停止手势检测。

        停止流程：
        1. 设置camera_running为False，停止帧循环
        2. 释放摄像头资源
        3. 关闭手势检测器
        4. 重置UI状态（按钮、信息栏、摄像头画面）
        """
        self.camera_running = False

        # 重置按钮状态
        self.gesture_btn.config(text="▶  手势检测", bg=C_GREEN, activebackground="#22c55e")
        self.gesture_btn.bind("<Enter>", lambda e: self.gesture_btn.config(bg="#22c55e"))
        self.gesture_btn.bind("<Leave>", lambda e: self.gesture_btn.config(bg=C_GREEN))

        # 释放摄像头资源
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        # 关闭手势检测器
        if self.gc:
            try:
                self.gc.detector.close()
            except Exception:
                pass
            self.gc = None

        # 重置UI显示
        self.camera_label.config(image="", text="摄像头未启动")
        self.camera_label.image = None
        self.gesture_info.config(text="")
        self.fps_label.config(text="")

    def _update_frame(self):
        """主帧循环: 读取摄像头 → 检测 → 分类 → 状态机 → 执行动作 → 刷新画面。

        这是手势检测的核心循环，每30ms调用一次（约33fps）。

        处理流程：
        1. 检查摄像头是否正在运行
        2. 读取摄像头帧
        3. BGR→RGB颜色空间转换
        4. 调用GestureController处理帧（检测→分类→状态机）
        5. 在画面上绘制手部关键点
        6. 显示识别到的手势名称
        7. 执行状态机触发的动作
        8. 处理鼠标控制模式
        9. 计算并显示FPS
        10. 水平翻转画面（镜像显示）
        11. 等比缩放画面适配容器
        12. 更新摄像头画面显示
        13. 安排下一帧更新

        注意：
        - 帧率约33fps，使用self.after(30, ...)实现
        - 水平翻转是为了让用户看到镜像画面，更自然
        - 手部检测在翻转前进行，确保坐标系一致
        """
        # 检查摄像头是否正在运行
        if not self.camera_running:
            return

        # 读取摄像头帧
        ret, frame = self.cap.read()
        if not ret:
            self.after(30, self._update_frame)
            return

        # BGR→RGB颜色空间转换（OpenCV使用BGR，其他库使用RGB）
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 核心管线: 检测 → 分类 → 状态机，结果存入 gc 的属性中
        self.gc.process_frame(frame)

        # 在画面上绘制手部关键点连线
        if self.gc.hand_landmarks_to_draw:
            draw_landmarks_on_frame(frame, self.gc.hand_landmarks_to_draw)

        # 实时显示当前识别到的手势名称
        if self.gc.latest_gesture_name:
            self.gesture_info.config(text=f"识别: {self.gc.latest_gesture_name}", fg=C_DIM)

        # 状态机产生了动作（翻页/截图/暂停等），执行并更新 UI
        if self.gc.latest_gesture:
            print(f"  [动作] {self.gc.latest_gesture}")
            self._handle_gesture(self.gc.latest_gesture)

        # 鼠标控制模式: V手势移动光标
        if self.gc.pending_mouse_pos:
            tx, ty = self.gc.pending_mouse_pos
            try:
                pyautogui.moveTo(tx, ty)
            except Exception:
                pass

        # 显示鼠标控制模式状态
        if self.gc.mouse_exited:
            self.gesture_info.config(text="已退出鼠标控制模式", fg=C_DIM)

        if self.gc.mouse_control_active:
            self.gesture_info.config(text="鼠标控制模式（V手势移动）", fg=C_CYAN)

        # FPS计算（每秒更新一次）
        self.fps_frame_count += 1
        elapsed = (cv2.getTickCount() - self.fps_start_time) / cv2.getTickFrequency()
        if elapsed >= 1.0:
            self.current_fps = self.fps_frame_count / elapsed
            self.fps_frame_count = 0
            self.fps_start_time = cv2.getTickCount()

        self.fps_label.config(text=f"FPS {self.current_fps:.0f}")

        # 检测已完成，显示前水平翻转，让用户看到镜像画面
        # 注意：翻转在检测之后进行，确保坐标系一致
        frame = cv2.flip(frame, 1)

        # 翻转后再绘制文字，避免镜像
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # 等比缩放画面以适配容器大小（使用缓存的尺寸）
        cw = self._cam_w
        ch = self._cam_h
        if cw > 1 and ch > 1:
            ih, iw = frame.shape[:2]
            ratio = min(cw / iw, ch / ih)
            new_w = int(iw * ratio)
            new_h = int(ih * ratio)
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame

        # 已经是 RGB，直接传给 PIL，无需再转换
        img = Image.fromarray(resized)
        imgtk = ImageTk.PhotoImage(image=img)
        self.camera_label.config(image=imgtk, text="")
        self.camera_label.image = imgtk  # 必须持有引用，否则被 GC 回收导致画面消失

        self.after(30, self._update_frame)

    # 动作映射表：动作名称 → (按键列表, 显示文本, 颜色)
    # 用于将状态机返回的动作转换为具体的键盘操作和UI显示
    _ACTION_MAP = {
        "next_page":           (["nexttrack", "right"], "下一首 / 右 →",     C_GREEN),
        "prev_page":           (["prevtrack", "left"],  "← 上一首 / 左",     C_GREEN),
        "key_down":            (["down"],               "↓ 方向键下",        C_ACCENT),
        "fist_select":         ([],                     "✊ 握拳 - 选择/暂停", C_GREEN),
        "screenshot":          ([],                     "📸 截图已保存!",     C_CYAN),
        "music_pause":         (["playpause"],          "⏯ 播放 / 暂停",     C_YELLOW),
        "key_up":              (["up"],                 "↑ 方向键上",        C_ACCENT),
        "enter_mouse_control": ([],                     "🖱 进入鼠标控制模式",  C_CYAN),
        "mouse_control":       ([],                     "🖱 鼠标移动中",      C_CYAN),
    }

    def _handle_gesture(self, action):
        """处理状态机返回的动作。

        根据动作类型执行相应的键盘操作，并更新UI显示。

        Args:
            action: 动作名称（如"next_page"）或特殊元组（如("v_sign_holding", elapsed)）

        特殊处理：
        - ("v_sign_holding", elapsed): V手势保持中，显示倒计时
        - "screenshot": 截图动作，需要调用take_screenshot()
        - 其他动作: 按对应的键盘按键
        """
        # 特殊处理：V手势保持状态
        if isinstance(action, tuple) and action[0] == "v_sign_holding":
            remaining = max(0, self.gc.v_sign_duration - action[1])
            self.gesture_info.config(text=f"✌ 保持V手势... {remaining:.1f}s", fg=C_YELLOW)
            return

        # 从映射表获取动作配置
        entry = self._ACTION_MAP.get(action)
        if entry is None:
            return

        keys, text, color = entry

        # 执行键盘操作
        for k in keys:
            pyautogui.press(k)

        # 特殊处理：截图动作
        if action == "screenshot":
            self.gc.take_screenshot()

        # 更新UI显示
        self.gesture_info.config(text=text, fg=color)

    def run_game1(self):
        global game1_module
        if game1_module is None:
            game1_module = _load_game_module("game1", GAME1_DIR)
        if game1_module is None:
            self.gesture_info.config(text="游戏未找到", fg=C_RED)
            return
        try:
            bg = os.path.join(GAME1_DIR, "background.png")
            game = game1_module.WhackMoleGame(bg_path=bg)
            t = threading.Thread(target=game.run, daemon=True)
            t.start()
        except Exception as e:
            self.gesture_info.config(text=f"游戏启动失败: {e}", fg=C_RED)

    def run_game2(self):
        """启动 Road Rage 赛车游戏（子进程运行，避免 pygame 模块导入问题）"""
        import subprocess
        # PyInstaller 打包后，游戏 exe 在 _internal/road_rage_game/ 中
        if getattr(sys, 'frozen', False):
            game_exe = os.path.join(sys._MEIPASS, "road_rage_game", "road_rage.exe")
        else:
            game_exe = os.path.join(PROJECT_DIR, "road_rage_game", "road_rage.exe")
            if not os.path.exists(game_exe):
                # 开发模式：回退到直接运行 .py 脚本
                game_exe = None
                game_script = os.path.join(GAME2_DIR, "maingame_total_slow.py")
                if not os.path.exists(game_script):
                    self.gesture_info.config(text="Road Rage 游戏未找到", fg=C_RED)
                    return
        try:
            if game_exe and os.path.exists(game_exe):
                subprocess.Popen([game_exe])
            else:
                subprocess.Popen([sys.executable, game_script], cwd=GAME2_DIR)
            self.gesture_info.config(text="Road Rage 已启动！手势左右控制赛车", fg=C_CYAN)
        except Exception as e:
            self.gesture_info.config(text=f"游戏启动失败: {e}", fg=C_RED)

    def _on_close(self):
        self.stop_gesture()
        self.destroy()

    # ────────────────── 用户数据管理 ──────────────────

    def _activate_profile(self, name):
        """激活指定用户。

        激活后，手势检测将使用该用户的SVM模型。

        Args:
            name: 用户名
        """
        self.active_profile = name
        self.active_model_path = get_model_path(name)
        save_active_profile(name)
        self._update_profile_label()
        print(f"[激活] 当前用户: {name}, 模型路径: {self.active_model_path}")

    def _on_record(self):
        """处理"录入"按钮点击事件。

        录入流程：
        1. 弹出对话框让用户输入姓名
        2. 创建用户配置文件
        3. 停止手势检测（如果正在运行）
        4. 打开数据采集窗口
        """
        name = simpledialog.askstring("录入", "请输入姓名:", parent=self)
        if not name or not name.strip():
            return
        name = name.strip()

        # 创建用户配置文件
        create_profile(name)
        print(f"[录入] 创建用户: {name}")

        # 停止手势检测（如果正在运行）
        if self.camera_running:
            self.stop_gesture()

        # 打开数据采集窗口
        _CollectionWindow(self, name, is_append=False)

    def _on_append(self):
        """处理"追加录入"按钮点击事件。

        追加录入流程：
        1. 检查是否有已有用户
        2. 弹出选择对话框让用户选择用户
        3. 停止手势检测（如果正在运行）
        4. 打开数据采集窗口（追加模式）
        """
        profiles = list_all_profiles()
        if not profiles:
            messagebox.showinfo("提示", "暂无已有用户，请先录入。", parent=self)
            return

        # 停止手势检测（如果正在运行）
        if self.camera_running:
            self.stop_gesture()

        def _start_append(name):
            """回调函数：打开数据采集窗口（追加模式）"""
            print(f"[追加录入] 用户: {name}")
            _CollectionWindow(self, name, is_append=True)

        # 弹出选择对话框
        _PickDialog(self, "选择用户", profiles, callback=_start_append)

    def _on_load_profile(self):
        """处理"加载"按钮点击事件。

        加载流程：
        1. 检查是否有已训练的用户
        2. 弹出选择对话框让用户选择用户
        3. 调用_do_load_profile激活用户
        """
        profiles = list_profiles()
        if not profiles:
            messagebox.showinfo("提示", "暂无已训练的用户，请先录入并训练。", parent=self)
            return

        # 弹出选择对话框
        _PickDialog(self, "加载用户", profiles, callback=self._do_load_profile)

    def _do_load_profile(self, name):
        """加载并激活指定用户。

        Args:
            name: 用户名
        """
        print(f"[加载] 用户: {name}")
        self._activate_profile(name)

        # 如果手势检测正在运行，重启以加载新模型
        if self.camera_running:
            self.stop_gesture()
            self.start_gesture()

        messagebox.showinfo("完成", f"已加载用户: {name}", parent=self)

    def _on_delete_profile(self):
        """处理"删除"按钮点击事件。

        删除流程：
        1. 检查是否有用户
        2. 弹出选择对话框让用户选择用户
        3. 调用_do_delete_profile删除用户
        """
        profiles = list_all_profiles()
        if not profiles:
            messagebox.showinfo("提示", "暂无用户可删除。", parent=self)
            return

        # 弹出选择对话框
        _PickDialog(self, "删除用户", profiles, callback=self._do_delete_profile)

    def _do_delete_profile(self, name):
        """删除指定用户。

        删除流程：
        1. 弹出确认对话框
        2. 删除用户配置文件目录
        3. 如果删除的是当前激活用户，清除激活状态
        4. 显示完成消息

        Args:
            name: 用户名

        注意：此操作不可逆，会删除用户的所有数据和模型。
        """
        # 弹出确认对话框
        if not messagebox.askyesno("确认删除", f"确定要删除用户 \"{name}\" 的所有数据吗？", parent=self):
            return

        print(f"[删除] 用户: {name}")

        # 删除用户配置文件目录
        delete_profile(name)

        # 如果删除的是当前激活用户，清除激活状态
        if self.active_profile == name:
            self.active_profile = None
            self.active_model_path = None
            save_active_profile(None)
            self._update_profile_label()

        messagebox.showinfo("完成", f"已删除用户: {name}", parent=self)


# ────────────────── dialogs ──────────────────

class _PickDialog(tk.Toplevel):
    """通用列表选择弹窗。阻塞式: wait_window 直到用户选择后调用 callback。"""

    def __init__(self, parent, title, options, callback):
        super().__init__(parent)
        self.title(title)
        self.resizable(False, False)
        self.configure(bg=C_BG)
        self.grab_set()
        self.callback = callback
        self.result = None

        tk.Label(self, text=title, font=("微软雅黑", 14, "bold"),
                 bg=C_BG, fg=C_TEXT).pack(pady=(16, 10))

        list_frame = tk.Frame(self, bg=C_BG)
        list_frame.pack(padx=20, pady=4)

        lb = tk.Listbox(
            list_frame, font=("微软雅黑", 12), width=22,
            height=min(10, len(options)),
            bg=C_CARD, fg=C_TEXT, selectbackground=C_ACCENT,
            selectforeground="white", bd=0, highlightthickness=1,
            highlightbackground=C_BORDER, relief=tk.FLAT
        )
        lb.pack(side=tk.LEFT, fill=tk.BOTH)

        sb = tk.Scrollbar(list_frame, orient=tk.VERTICAL, command=lb.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        lb.config(yscrollcommand=sb.set)

        for o in options:
            lb.insert(tk.END, o)
        lb.select_set(0)

        def on_ok():
            sel = lb.curselection()
            if not sel:
                return
            self.result = options[sel[0]]
            self.destroy()

        lb.bind("<Double-Button-1>", lambda e: on_ok())
        self.bind("<Return>", lambda e: on_ok())

        btn_frame = tk.Frame(self, bg=C_BG)
        btn_frame.pack(pady=(8, 16))
        _make_btn(btn_frame, "确定", C_ACCENT, "#6348e0", on_ok).pack()

        # center on parent
        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - self.winfo_width()) // 2
        y = parent.winfo_y() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{x}+{y}")

        self.wait_window()
        if self.result:
            self.callback(self.result)


class _CollectionWindow(tk.Toplevel):
    """数据采集窗口，用于采集手势数据训练SVM模型。

    主要功能：
    - 显示摄像头画面和手部关键点
    - 按数字键0-7标记当前手势
    - 持续采集手势数据直到松开按键
    - 关闭窗口时自动训练模型

    交互方式：
    - 按住数字键0-7：持续采集当前手势
    - 松开按键：停止采集
    - 关闭窗口：自动训练模型并激活用户

    属性：
        name: 用户名
        is_append: 是否追加模式（True: 追加到已有数据，False: 新建）
        cap: OpenCV摄像头对象
        detector: MediaPipe手部检测器
        sample_count: 已采集的样本数
        gesture_counts: 每种手势的样本数统计
        current_label_idx: 当前标记的手势索引
        collecting: 是否正在采集

    数据格式：
        每行数据格式：标签索引,特征1,特征2,...,特征42
        例如：0,0.123,0.456,...,0.789

    使用流程：
        1. 打开窗口，显示摄像头画面
        2. 按数字键0-7标记手势
        3. 按住按键持续采集数据
        4. 松开按键停止采集
        5. 关闭窗口，自动训练模型
    """

    def __init__(self, parent, name, is_append=False):
        """初始化数据采集窗口。

        Args:
            parent: 主窗口App实例
            name: 用户名
            is_append: 是否追加模式
                - True: 追加到已有数据
                - False: 新建（覆盖已有数据）

        初始化流程：
        1. 设置窗口属性
        2. 打开摄像头
        3. 创建MediaPipe检测器
        4. 加载已有数据统计（如果是追加模式）
        5. 构建UI界面
        6. 绑定键盘事件
        7. 启动帧循环
        """
        super().__init__(parent)
        self.name = name
        self.is_append = is_append
        self.title(f"{'追加录入' if is_append else '录入'} - {name}")
        self.geometry("820x640")
        self.configure(bg=C_BG)
        self.resizable(True, True)
        self.grab_set()

        # 打开摄像头
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            messagebox.showerror("错误", "无法打开摄像头", parent=parent)
            self.destroy()
            return

        self.detector = GestureDetector(
            model_path=os.path.join(PROJECT_DIR, "hand", "hand_landmarker.task")
        )
        self.sample_count = 0
        self.gesture_counts = {name: 0 for name in GESTURE_LABELS}
        self.current_label_idx = None
        self.collecting = False
        self._flash_msg = ""
        self._flash_time = 0

        # 打开 CSV 文件句柄，采集期间保持打开，避免每帧 open/close
        from hand.data_manager import get_csv_path
        self._csv_path = get_csv_path(name)
        self._csv_fh = open(self._csv_path, "a", newline="")

        # ── layout ──
        # top info
        top = tk.Frame(self, bg=C_SURFACE, height=40)
        top.pack(fill=tk.X)
        top.pack_propagate(False)
        tk.Label(
            top,
            text="按住数字键 0-7 标记手势  |  0=握拳  1=张开  2=V  3=食指上  4=食指右  5=食指左  6=拇指下  7=小拇指",
            font=("微软雅黑", 10), bg=C_SURFACE, fg=C_DIM
        ).pack(fill=tk.BOTH, expand=True)

        # camera
        cam_card = _card_frame(self)
        cam_card.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)

        self.camera_label = tk.Label(cam_card, bg="#111118")
        self.camera_label.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)

        self._coll_cam_w = 640
        self._coll_cam_h = 480
        self.camera_label.bind("<Configure>", self._on_coll_cam_resize)

        # bottom bar
        bottom = tk.Frame(self, bg=C_BG)
        bottom.pack(fill=tk.X, padx=12, pady=(0, 10))

        self.status_label = tk.Label(
            bottom, text="样本数: 0", font=("微软雅黑", 12, "bold"),
            bg=C_BG, fg=C_DIM
        )
        self.status_label.pack(side=tk.LEFT)

        self.current_label_display = tk.Label(
            bottom, text="", font=("微软雅黑", 13, "bold"),
            bg=C_BG, fg=C_GREEN
        )
        self.current_label_display.pack(side=tk.RIGHT)

        # per-gesture count display
        self.counts_label = tk.Label(
            self, text="", font=("Consolas", 9),
            bg=C_BG, fg=C_DIM, anchor=tk.W, justify=tk.LEFT
        )
        self.counts_label.pack(fill=tk.X, padx=14, pady=(0, 4))

        # load existing counts if appending
        if is_append:
            from hand.data_manager import get_csv_path
            csv_path = get_csv_path(name)
            if os.path.exists(csv_path):
                with open(csv_path, "r") as f:
                    for line in f:
                        parts = line.strip().split(",")
                        if len(parts) >= 2:
                            idx = int(parts[0])
                            if 0 <= idx < len(GESTURE_LABELS):
                                self.gesture_counts[GESTURE_LABELS[idx]] += 1
                                self.sample_count += 1
                self.status_label.config(text=f"样本数: {self.sample_count}")
                self._update_counts_display()

        self.bind("<KeyPress>", self._on_key_press)
        self.bind("<KeyRelease>", self._on_key_release)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._update()

    def _on_coll_cam_resize(self, event):
        """处理摄像头画面容器大小变化事件。

        缓存容器尺寸，用于后续的画面缩放。

        Args:
            event: 包含新的宽度和高度
        """
        self._coll_cam_w = event.width
        self._coll_cam_h = event.height

    def _update_counts_display(self):
        """更新每种手势的样本数显示。

        显示格式：手势名称:数量（如 fist:10 palm_open:5）
        """
        parts = []
        for name in GESTURE_LABELS:
            cnt = self.gesture_counts[name]
            if cnt > 0:
                short = name[:6]  # 截断名称，避免显示过长
                parts.append(f"{short}:{cnt}")
        self.counts_label.config(text="  ".join(parts) if parts else "")

    def _on_key_press(self, event):
        """处理键盘按下事件。

        当用户按下数字键0-7时，开始采集对应手势的数据。

        Args:
            event: 键盘事件，包含keycode
        """
        # 将按键映射到手势名称
        gesture_name = GESTURE_KEY_MAP.get(event.keycode)
        if gesture_name is None:
            return

        # 将手势名称映射到标签索引
        label_idx = GESTURE_NAME_TO_IDX.get(gesture_name)
        if label_idx is None:
            return

        # 开始采集
        self.current_label_idx = label_idx
        self.collecting = True
        self.current_label_display.config(text=f"当前: {gesture_name} (按住采集中)")

    def _on_key_release(self, event):
        """处理键盘释放事件。

        当用户松开按键时，停止采集数据。

        Args:
            event: 键盘事件
        """
        self.collecting = False
        self.current_label_idx = None
        self.current_label_display.config(text="")

    def _update(self):
        """采集帧循环: 检测手部 → 绘制关键点 → 按键时持续保存样本 → 刷新画面。

        这是数据采集的核心循环，每30ms调用一次（约33fps）。

        处理流程：
        1. 读取摄像头帧
        2. BGR→RGB颜色空间转换
        3. 检测手部关键点
        4. 绘制手部关键点连线
        5. 如果正在采集且检测到手部，保存样本
        6. 水平翻转画面（镜像显示）
        7. 显示采集状态信息
        8. 等比缩放画面适配容器
        9. 更新摄像头画面显示
        10. 安排下一帧更新

        注意：
        - 采集时使用flip_x=True，确保坐标系与镜像画面一致
        - 每5个样本更新一次UI，减少Tkinter事件处理开销
        - 采集状态信息显示1秒后消失
        """
        # 读取摄像头帧
        ret, frame = self.cap.read()
        if not ret:
            self.after(30, self._update)
            return

        # BGR→RGB颜色空间转换
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 检测手部关键点
        self.detector.detect(frame)

        # 绘制手部关键点连线
        if self.detector.landmarks:
            draw_landmarks_on_frame(frame, self.detector.landmarks)

        # 采集样本（按键时持续采集）
        if self.collecting and self.current_label_idx is not None:
            if self.detector.landmarks:
                # 归一化关键点，flip_x=True确保与镜像画面一致
                features = normalize_landmarks(self.detector.landmarks, flip_x=True)

                # 保存样本到CSV文件
                save_sample(self.name, self.current_label_idx, features, fh=self._csv_fh)
                self.sample_count += 1
                label_name = GESTURE_LABELS[self.current_label_idx]
                self.gesture_counts[label_name] += 1

                # 每5个样本更新一次UI，减少Tkinter事件处理开销
                if self.sample_count % 5 == 0:
                    self.status_label.config(text=f"样本数: {self.sample_count}")
                    self._update_counts_display()

                # 显示采集成功信息
                self._flash_msg = f"录入成功: {label_name}"
                self._flash_time = cv2.getTickCount() / cv2.getTickFrequency()
                print(f"  样本 #{self.sample_count}: {label_name} (idx={self.current_label_idx})")
            else:
                # 未检测到手部
                self._flash_msg = "未检测到手!"
                self._flash_time = cv2.getTickCount() / cv2.getTickFrequency()

        # 检测已完成，显示前水平翻转，让用户看到镜像画面
        frame = cv2.flip(frame, 1)

        # 翻转后再绘制文字，避免镜像
        if self._flash_msg and (cv2.getTickCount() / cv2.getTickFrequency() - self._flash_time < 1.0):
            color = (180, 230, 0) if "成功" in self._flash_msg else (255, 80, 0)
            cv2.putText(frame, self._flash_msg, (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        # resize (使用缓存的尺寸)
        cw = self._coll_cam_w
        ch = self._coll_cam_h
        if cw > 1 and ch > 1:
            ih, iw = frame.shape[:2]
            ratio = min(cw / iw, ch / ih)
            frame = cv2.resize(frame, (int(iw * ratio), int(ih * ratio)))

        img = Image.fromarray(frame)
        imgtk = ImageTk.PhotoImage(image=img)
        self.camera_label.config(image=imgtk)
        self.camera_label.image = imgtk

        self.after(30, self._update)

    def _on_close(self):
        """关闭数据采集窗口。

        关闭流程：
        1. 关闭CSV文件句柄
        2. 释放摄像头资源
        3. 关闭MediaPipe检测器
        4. 保存主窗口引用（因为destroy()后self.master不可靠）
        5. 销毁窗口
        6. 如果采集了样本，自动训练模型
        7. 训练完成后激活用户

        注意：
        - 必须在destroy()之前保存主窗口引用
        - 训练模型可能需要几秒钟，会显示"训练中..."提示
        - 训练完成后会自动激活该用户
        """
        # 关闭CSV文件句柄
        try:
            self._csv_fh.close()
        except Exception:
            pass

        # 释放摄像头资源
        try:
            self.cap.release()
        except Exception:
            pass

        # 关闭MediaPipe检测器
        try:
            self.detector.close()
        except Exception:
            pass

        # 先保存引用再 destroy()，因为 destroy() 后 self.master 不可靠
        parent = self.master
        name = self.name
        count = self.sample_count

        # 销毁窗口
        self.destroy()

        # 关闭采集窗口后自动训练模型
        if count > 0:
            print(f"\n[训练] 开始训练用户 '{name}' 的模型...")

            # 更新主窗口状态
            parent.gesture_info.config(text="训练中...", fg=C_YELLOW)
            parent.update_idletasks()

            # 训练模型
            ok, msg = train_model(name)
            print(f"[训练] {msg}")

            if ok:
                # 训练成功，激活用户
                parent._activate_profile(name)
                parent.gesture_info.config(
                    text=f"已录入并训练完成: {name} ({count}条样本)", fg=C_GREEN
                )
                messagebox.showinfo("训练完成", msg, parent=parent)
            else:
                # 训练失败
                parent.gesture_info.config(text=f"训练失败: {msg}", fg=C_RED)
                messagebox.showwarning("训练", msg, parent=parent)
        else:
            # 未采集任何样本
            print("[训练] 未采集任何样本，跳过训练")
            parent.gesture_info.config(text="未采集任何样本", fg=C_DIM)


if __name__ == "__main__":
    app = App()
    app.mainloop()
