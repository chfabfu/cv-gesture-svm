"""
code.py — GestureController 门面类

本模块是手势识别系统的门面（Facade）类，负责将手势检测和状态机组合在一起，
为UI层提供简洁的接口。

架构设计（门面模式）:
  GestureController（本模块）
  ├── GestureDetector: 负责手部检测和手势分类
  └── GestureStateMachine: 负责状态管理和动作触发

职责:
  1. 将 GestureDetector（检测+分类）和 GestureStateMachine（状态机）组合在一起
  2. 对外提供 process_frame() 接口，UI 层只需调用这一个方法
  3. 管理鼠标控制和截图功能
  4. 缓存最新的检测结果，供UI层读取

数据流:
  摄像头帧 → process_frame() → detect(异步) → classify(SVM) → state_machine.update
  → 更新属性（latest_gesture, pending_mouse_pos等） → UI层读取并执行

依赖关系:
  - gesture_detector.py: 提供手部检测和手势分类
  - gesture_sm.py: 提供状态机和动作触发
  - pyautogui: 提供鼠标控制和截图功能

使用示例:
    controller = GestureController(ml_model_path="path/to/model.pkl")

    # 每帧调用
    controller.process_frame(frame)

    # 读取结果
    if controller.latest_gesture:
        print(f"动作: {controller.latest_gesture}")
    if controller.pending_mouse_pos:
        pyautogui.moveTo(*controller.pending_mouse_pos)
"""
import os
import sys
from datetime import datetime

import pyautogui

from .gesture_detector import GestureDetector
from .gesture_sm import GestureStateMachine

# 禁用 pyautogui 的安全限制（手势控制需要全屏移动鼠标）
# 注意：这会禁用 pyautogui 的 FAILSAFE 功能，鼠标移到屏幕角落不会触发异常
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0  # 禁用命令间的暂停，提高响应速度

# 路径配置
_HAND_DIR = os.path.dirname(__file__)
_MODEL_PATH = os.path.join(_HAND_DIR, "hand_landmarker.task")
# 截图保存到 exe 同级目录（打包后 exe 在 _internal/ 的上一级）
if getattr(sys, 'frozen', False):
    _SCREENSHOT_DIR = os.path.join(os.path.dirname(sys.executable), "screenshots")
else:
    _SCREENSHOT_DIR = os.path.join(os.path.dirname(_HAND_DIR), "screenshots")


class GestureController:
    """手势控制器门面类，整合检测、分类和状态机功能。

    主要功能：
    - 整合手势检测和状态机
    - 提供简洁的process_frame()接口
    - 管理鼠标控制模式
    - 提供截图功能

    属性：
        latest_gesture: 最新触发的动作（如"next_page"、"screenshot"）
        latest_gesture_name: 最新识别的手势名称（如"index_right"）
        hand_landmarks_to_draw: 用于绘制的手部关键点
        pending_mouse_pos: 待执行的鼠标位置（用于鼠标控制模式）
        mouse_exited: 是否刚退出鼠标控制模式
        mouse_control_active: 是否处于鼠标控制模式
        v_sign_duration: V手势保持时间阈值（秒）

    使用流程：
        1. 创建GestureController实例
        2. 每帧调用process_frame(frame)
        3. 读取属性获取结果
        4. 根据结果执行相应操作
    """

    def __init__(self, ml_model_path=None):
        """初始化手势控制器。

        Args:
            ml_model_path: SVM模型文件路径（.pkl文件）
                          如果为None，使用默认路径
        """
        # 初始化检测器和状态机
        self.detector = GestureDetector(model_path=_MODEL_PATH, ml_model_path=ml_model_path)
        self.sm = GestureStateMachine()

        # 创建截图目录
        os.makedirs(_SCREENSHOT_DIR, exist_ok=True)

        # 最新检测结果（供UI层读取）
        self.latest_gesture = None  # 最新触发的动作
        self.latest_gesture_name = None  # 最新识别的手势名称
        self.hand_landmarks_to_draw = None  # 用于绘制的手部关键点

        # 鼠标控制状态
        self.pending_mouse_pos = None  # 待执行的鼠标位置
        self.mouse_exited = False  # 是否刚退出鼠标控制模式
        self.mouse_control_active = False  # 是否处于鼠标控制模式

        # 暴露V手势保持时间阈值，供UI层显示倒计时
        self.v_sign_duration = self.sm.v_sign_duration

    def process_frame(self, frame):
        """处理一帧画面，更新内部状态。

        这是UI层的主要接口，每帧调用一次。

        处理流程：
        1. 重置上一帧的结果
        2. 调用检测器进行异步检测
        3. 获取检测到的手部关键点
        4. 调用分类器识别手势
        5. 调用状态机更新状态并触发动作
        6. 更新属性供UI层读取

        Args:
            frame: RGB格式的摄像头画面（numpy数组）

        属性更新：
            - latest_gesture: 最新触发的动作（如"next_page"）
            - latest_gesture_name: 最新识别的手势名称（如"index_right"）
            - hand_landmarks_to_draw: 用于绘制的手部关键点
            - pending_mouse_pos: 待执行的鼠标位置
            - mouse_exited: 是否刚退出鼠标控制模式
            - mouse_control_active: 是否处于鼠标控制模式
        """
        # 重置上一帧的结果
        self.latest_gesture = None
        self.latest_gesture_name = None
        self.pending_mouse_pos = None
        self.mouse_exited = False

        # 异步检测手部关键点
        self.detector.detect(frame)
        self.hand_landmarks_to_draw = self.detector.landmarks

        # 分类手势
        gesture_name = self.detector.classify(self.detector.landmarks)
        self.latest_gesture_name = gesture_name

        # 状态机处理，返回动作
        action = self.sm.update(gesture_name, self.detector.landmarks)

        # 更新鼠标控制状态
        self.mouse_control_active = self.sm.state == "mouse"
        self.pending_mouse_pos = self.sm.pending_mouse_pos
        self.mouse_exited = self.sm.mouse_exited

        # 如果有动作，保存供UI层读取
        if action is not None:
            self.latest_gesture = action

    def take_screenshot(self):
        """截取当前屏幕并保存。

        截图保存到 screenshots/ 目录，文件名格式：screenshot_YYYYMMDD_HHMMSS.png

        Returns:
            str: 截图文件路径
        """
        screenshot = pyautogui.screenshot()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(_SCREENSHOT_DIR, f"screenshot_{timestamp}.png")
        screenshot.save(filename)
        return filename
