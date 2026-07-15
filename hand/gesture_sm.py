"""
gesture_sm.py — 手势状态机

本模块实现手势状态机，负责将连续的手势识别结果转换为离散的动作指令。
状态机是手势控制系统的核心逻辑组件，决定了何时触发什么动作。

三状态模型:
  idle → (握拳) → active → (V手势保持) → holding_v → (持续5秒) → mouse → (丢失V手势) → idle

状态说明：
  - idle: 空闲状态，等待握拳激活
  - active: 激活状态，可以触发方向手势和特殊手势
  - holding_v: V手势保持中，等待进入鼠标模式
  - mouse: 鼠标控制模式，V手势控制光标移动

激活机制:
  - 握拳(fist) → 进入 active 状态，此时食指方向手势可触发翻页
  - 握拳后立即做特殊手势: V→鼠标控制, 张开→截图, 小拇指→暂停, 食指上→方向键上

投票机制:
  使用 history_size=3 的滑动窗口，至少 history_threshold=50% 的帧认同才采纳手势，
  避免单帧误检导致误触发。这是为了提高识别的稳定性。

冷却机制:
  每个动作有独立的冷却时间（默认 0.15s），防止连续重复触发。
  特殊动作（截图、暂停、方向键上）有更长的冷却时间（1.0s）。

依赖关系：
  - cv2: 用于获取时间戳
  - pyautogui: 用于获取屏幕尺寸和执行鼠标操作

使用示例：
    sm = GestureStateMachine()
    action = sm.update("index_right")  # 返回 "next_page"
    action = sm.update("fist")  # 返回 "fist_select"
"""
import cv2
import pyautogui

# 三种状态定义
_IDLE = "idle"           # 空闲，等待握拳激活
_HOLDING_V = "holding_v" # V手势保持中，等待进入鼠标模式
_MOUSE = "mouse"         # 鼠标控制模式


class GestureStateMachine:
    """手势状态机，将手势识别结果转换为动作指令。

    主要功能：
    - 维护手势状态（idle/active/holding_v/mouse）
    - 实现投票机制，提高识别稳定性
    - 实现冷却机制，防止重复触发
    - 处理鼠标控制模式

    属性：
        state: 当前状态（_IDLE/_HOLDING_V/_MOUSE）
        active: 是否处于激活状态
        pending_mouse_pos: 待执行的鼠标位置（用于鼠标控制模式）
        mouse_exited: 是否刚退出鼠标控制模式
        v_sign_duration: V手势保持时间阈值（秒）

    状态转换规则：
        idle → (握拳) → active
        active → (V手势) → holding_v
        holding_v → (保持5秒) → mouse
        mouse → (丢失V手势) → idle

    使用流程：
        1. 创建GestureStateMachine实例
        2. 每帧调用update(gesture, landmarks)方法
        3. 根据返回的动作字符串执行相应操作
    """

    # 预定义方向手势集合，用于 O(1) 成员检测
    # 使用frozenset提高查找性能
    _DIRECTION_GESTURES = frozenset({"index_right", "index_left", "thumb_down"})

    def __init__(self, v_sign_duration=5.0, v_miss_tolerance=5,
                 history_size=3, history_threshold=0.5,
                 mouse_smooth_factor=0.5):
        """初始化手势状态机。

        Args:
            v_sign_duration: V手势保持时间阈值（秒），超过此时间进入鼠标模式
                           默认5.0秒，可根据用户习惯调整
            v_miss_tolerance: 鼠标模式下V手势丢失容忍帧数
                             默认5帧，约150ms（假设30fps）
                             超过此帧数退出鼠标模式
            history_size: 投票滑动窗口大小（帧数）
                         默认3帧，越大越稳定但响应越慢
            history_threshold: 投票阈值（0-1之间）
                              默认0.5，即至少50%的帧识别为同一手势才采纳
            mouse_smooth_factor: 鼠标移动平滑因子（0-1之间）
                                默认0.5，越大越平滑但延迟越高
        """
        # 配置参数
        self.v_sign_duration = v_sign_duration
        self.v_miss_tolerance = v_miss_tolerance
        self.history_size = history_size
        self.history_threshold = history_threshold
        self.mouse_smooth_factor = mouse_smooth_factor

        # 初始化状态
        self._reset()

    def _reset(self):
        """重置状态机到初始状态。

        重置内容：
        - 状态：idle
        - 激活状态：False
        - 手势历史：清空
        - 动作冷却时间：清空
        - 鼠标位置：清空
        """
        # 状态相关
        self.state = _IDLE
        self.active = False
        self.index_triggered = False
        self.reset_counter = 0
        self.reset_threshold = 3  # 重置index_triggered所需的连续非方向手势帧数

        # 握拳相关
        self.fist_counter = 0
        self.fist_memory = 5  # 握拳后的特殊手势窗口帧数

        # V手势相关
        self.v_start_time = 0
        self.v_miss_count = 0

        # 鼠标控制相关
        self.smooth_x = 0.0
        self.smooth_y = 0.0

        # 投票机制
        self.gesture_history = []
        self.last_action_time = {}
        self.action_cooldown = 0.15  # 默认冷却时间（秒）
        # 特殊动作的冷却时间（秒）
        self.action_cooldowns = {
            "screenshot": 1.0,   # 截图冷却时间较长，防止连续截图
            "music_pause": 1.0,  # 暂停冷却时间较长，防止连续暂停
            "key_up": 1.0,       # 方向键上冷却时间较长
        }

        # 鼠标状态
        self.mouse_exited = False
        self.pending_mouse_pos = None

        # 缓存屏幕尺寸，避免每帧调用 pyautogui.size()
        self._screen_w, self._screen_h = pyautogui.size()

    def reset(self):
        """手动重置状态机到初始状态。

        用于程序重置或用户切换时调用。
        """
        self._reset()

    def update(self, gesture, landmarks=None):
        """每帧调用一次，输入手势名称，输出动作（或 None）。

        这是状态机的主要接口，每帧调用一次。

        Args:
            gesture: SVM分类器识别的手势名称（如"index_right"）
                    如果为None，表示未识别到手势
            landmarks: MediaPipe输出的21个手部关键点（可选）
                      用于鼠标控制模式

        Returns:
            str或tuple或None: 动作指令，如"next_page"、"screenshot"等
                              如果不需要触发动作，返回None
                              特殊情况：("v_sign_holding", elapsed)表示V手势保持中

        处理流程：
            1. 重置鼠标状态
            2. 如果手势为None，处理无手势情况
            3. 将手势加入历史记录
            4. 滑动窗口投票，提取稳定手势
            5. 根据当前状态分发到对应处理函数
        """
        self.mouse_exited = False
        self.pending_mouse_pos = None

        if gesture is None:
            return self._handle_none()

        # 滑动窗口投票: 只有多帧识别为同一手势才采纳，防止单帧抖动
        self.gesture_history.append(gesture)
        if len(self.gesture_history) > self.history_size:
            self.gesture_history.pop(0)

        # 小窗口直接用 list.count，避免构建 dict
        min_votes = max(2, int(self.history_size * self.history_threshold))
        stable = None
        for g in set(self.gesture_history):
            if self.gesture_history.count(g) >= min_votes:
                stable = g
                break
        if stable is None:
            return None

        # 根据当前状态分发处理
        if self.state == _MOUSE:
            return self._handle_mouse(stable, landmarks)
        if self.state == _HOLDING_V:
            return self._handle_holding_v(stable)

        return self._handle_normal(stable)

    # ---- 内部处理函数 ----

    def _handle_none(self):
        """处理未识别到手势的情况。

        当SVM分类器返回None（置信度不足）时调用此函数。

        处理逻辑：
        - 鼠标模式：累加丢失计数，超过容忍帧数退出鼠标模式
        - V手势保持：退回idle状态
        - 通用：递减fist_counter，清空手势历史

        Returns:
            None: 不触发任何动作
        """
        if self.state == _MOUSE:
            # 鼠标模式下，累加丢失计数
            self.v_miss_count += 1
            if self.v_miss_count >= self.v_miss_tolerance:
                self._exit_mouse()
            return None

        if self.state == _HOLDING_V:
            # V手势保持中，退回idle状态
            self.state = _IDLE
            self.active = True

        # 递减fist_counter（特殊手势窗口）
        self.fist_counter = max(0, self.fist_counter - 1)
        # 清空手势历史，重新开始投票
        self.gesture_history.clear()
        return None

    def _handle_mouse(self, gesture, landmarks):
        """处理鼠标控制模式下的手势。

        鼠标控制模式下，只有V手势能维持鼠标模式，其他手势或丢失手势会退出。

        Args:
            gesture: 稳定后的手势名称
            landmarks: MediaPipe输出的21个手部关键点

        Returns:
            str或None: "mouse_control"表示鼠标移动中，None表示无动作
        """
        if gesture == "v_sign" and landmarks:
            # V手势持续，移动鼠标
            self.v_miss_count = 0
            self._move_mouse(landmarks)
            return "mouse_control"

        # 非V手势，累加丢失计数
        self.v_miss_count += 1
        if self.v_miss_count >= self.v_miss_tolerance:
            self._exit_mouse()
        return None

    def _handle_holding_v(self, gesture):
        """处理V手势保持状态。

        V手势保持状态是进入鼠标模式的过渡状态。
        需要保持V手势超过v_sign_duration秒才能进入鼠标模式。

        Args:
            gesture: 稳定后的手势名称

        Returns:
            tuple或str或None:
                - ("v_sign_holding", elapsed): V手势保持中，elapsed为已保持时间
                - "enter_mouse_control": 进入鼠标模式
                - None: 无动作
        """
        if gesture != "v_sign":
            # 非V手势，退回idle状态
            self.state = _IDLE
            self.active = True
            return None

        # 计算V手势保持时间
        now = cv2.getTickCount() / cv2.getTickFrequency()
        elapsed = now - self.v_start_time

        if elapsed >= self.v_sign_duration:
            # 保持时间足够，进入鼠标模式
            self._enter_mouse()
            return "enter_mouse_control"

        # 返回保持状态和已用时间
        return ("v_sign_holding", elapsed)

    def _handle_normal(self, gesture):
        """处理正常模式下的手势（最复杂的状态）。

        正常模式包含多个子逻辑：
        1. 握拳 → 激活系统，设置 fist_counter 作为"特殊手势窗口"
        2. fist_counter > 0 时的特殊组合: V→鼠标, 张开→截图, 小拇指→暂停, 食指上→↑
        3. active 状态: 食指方向触发翻页（需先握拳激活）
        4. 非 active 状态: 食指方向直接翻页（无需握拳）

        Args:
            gesture: 稳定后的手势名称

        Returns:
            str或None: 动作指令或None
        """
        # 1. 握拳: 激活系统，进入特殊手势窗口
        # 握拳是激活手势控制系统的主要方式
        if gesture == "fist":
            self.fist_counter = self.fist_memory  # 设置特殊手势窗口帧数
            self.active = True  # 激活系统
            self.index_triggered = False  # 重置方向手势触发标志
            self.reset_counter = 0  # 重置计数器
            if self._can_trigger("fist_select"):
                return "fist_select"
            return None

        # 2. 握拳后的特殊手势窗口（fist_counter 递减归零后失效）
        # 握拳后的几帧内，可以触发特殊手势组合
        if self.fist_counter > 0:
            self.fist_counter -= 1  # 递减窗口帧数

            # V手势: 进入V手势保持状态，准备进入鼠标模式
            if gesture == "v_sign":
                self.state = _HOLDING_V
                self.v_start_time = cv2.getTickCount() / cv2.getTickFrequency()
                return ("v_sign_holding", 0)

            # 张开手掌: 截图（需要冷却时间）
            if gesture == "palm_open" and self._can_trigger("screenshot"):
                self._deactivate()  # 截图后退出激活状态
                return "screenshot"

            # 小拇指: 播放/暂停（需要冷却时间）
            if gesture == "pinky" and self._can_trigger("music_pause"):
                self._deactivate()  # 暂停后退出激活状态
                return "music_pause"

            # 食指向上: 方向键上（需要冷却时间）
            if gesture == "index_up" and self._can_trigger("key_up"):
                self._deactivate()  # 按键后退出激活状态
                return "key_up"

        # 3. active 状态: 方向手势触发翻页（需先握拳激活）
        # index_triggered 防止长按重复触发，需要做非方向手势重置
        if self.active:
            if gesture in self._DIRECTION_GESTURES and not self.index_triggered:
                # 方向手势映射到动作
                action = {"index_right": "next_page", "index_left": "prev_page",
                          "thumb_down": "key_down"}[gesture]
                if self._can_trigger(action):
                    self.index_triggered = True  # 标记已触发，防止重复
                    self.reset_counter = 0
                    return action
            elif gesture not in self._DIRECTION_GESTURES:
                # 非方向手势: 累加重置计数器，达到阈值后允许再次触发方向手势
                self.reset_counter += 1
                if self.reset_counter >= self.reset_threshold:
                    self.index_triggered = False
                    self.reset_counter = 0
            else:
                self.reset_counter = 0
        else:
            # 未激活: 食指方向可直接翻页（无需先握拳）
            if gesture == "index_right" and self._can_trigger("next_page"):
                return "next_page"
            if gesture == "index_left" and self._can_trigger("prev_page"):
                return "prev_page"

        return None

    # ---- 辅助函数 ----

    def _can_trigger(self, action):
        """检查动作是否可以触发（冷却时间检查）。

        每个动作都有独立的冷却时间，防止连续重复触发。
        默认冷却时间0.15秒，特殊动作（截图、暂停、方向键上）有更长的冷却时间。

        Args:
            action: 动作名称（如"next_page"、"screenshot"）

        Returns:
            bool: 如果可以触发返回True，否则返回False
        """
        now = cv2.getTickCount() / cv2.getTickFrequency()
        last = self.last_action_time.get(action, 0)
        cooldown = self.action_cooldowns.get(action, self.action_cooldown)

        if now - last >= cooldown:
            self.last_action_time[action] = now  # 更新最后触发时间
            return True
        return False

    def _deactivate(self):
        """退出激活状态，重置相关标志。

        用于特殊手势（截图、暂停等）执行后，退出激活状态。
        """
        self.active = False
        self.index_triggered = False
        self.reset_counter = 0
        self.gesture_history.clear()  # 清空历史，重新开始投票

    def _enter_mouse(self):
        """进入鼠标控制模式。

        当V手势保持时间超过阈值时调用。
        进入鼠标模式后，V手势将控制光标移动。
        """
        self.state = _MOUSE
        self.v_miss_count = 0
        self._deactivate()  # 退出激活状态

    def _exit_mouse(self):
        """退出鼠标控制模式。

        当V手势丢失超过容忍帧数时调用。
        退出后返回idle状态，等待重新激活。
        """
        self.state = _IDLE
        self.v_miss_count = 0
        self.pending_mouse_pos = None
        self.mouse_exited = True  # 标记刚退出鼠标模式
        self.gesture_history.clear()  # 清空历史，重新开始投票

    def _move_mouse(self, landmarks):
        """根据食指指尖位置移动鼠标。

        使用指数移动平均（EMA）平滑鼠标移动，避免抖动。
        食指指尖（landmarks[8]）的位置映射到屏幕坐标。

        Args:
            landmarks: MediaPipe输出的21个手部关键点

        坐标转换：
            - landmarks[8].x: 食指指尖的x坐标（0-1范围）
            - landmarks[8].y: 食指指尖的y坐标（0-1范围）
            - 乘以屏幕尺寸得到像素坐标
            - x坐标需要翻转（1 - x），因为用户看到的是镜像画面
        """
        # 食指指尖关键点索引为8
        idx_tip = landmarks[8]

        # 将归一化坐标转换为屏幕像素坐标
        # x坐标需要翻转，因为用户看到的是镜像画面
        raw_x = (1 - idx_tip.x) * self._screen_w
        raw_y = idx_tip.y * self._screen_h

        # 指数移动平均（EMA）平滑鼠标移动
        # smooth_factor越大，越平滑但延迟越高
        self.smooth_x += (raw_x - self.smooth_x) * self.mouse_smooth_factor
        self.smooth_y += (raw_y - self.smooth_y) * self.mouse_smooth_factor

        # 设置待执行的鼠标位置
        self.pending_mouse_pos = (int(self.smooth_x), int(self.smooth_y))
