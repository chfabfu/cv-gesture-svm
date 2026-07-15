import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2
from mediapipe import solutions
import numpy as np
from datetime import datetime
import os
import urllib.request
import pyautogui

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
script_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(script_dir, "hand_landmarker.task")

def download_model():
    if not os.path.exists(MODEL_PATH):
        print("正在下载手部检测模型...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("模型下载完成!")

class GestureController:
    def __init__(self):
        download_model()

        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            result_callback=self._on_result
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

        self.screenshot_dir = "screenshots"
        os.makedirs(self.screenshot_dir, exist_ok=True)

        self.prev_y = None
        self.is_fist = False
        self.fist_start_time = None
        self.slide_threshold = 0.08
        self.fist_duration = 0.3  
        self.slide_detected = False

        self.frame = None
        self.latest_gesture = None
        self.hand_landmarks_to_draw = None
        
        self.last_action_time = {}
        self.action_cooldown = 1.0

        self.gesture_history = []
        self.history_window_size = 5
        
        self.is_active = False
        self.index_triggered = False
        self.reset_counter = 0
        self.reset_threshold = 10

        self.was_fist = False
        self.fist_counter = 0
        self.fist_memory = 5

        self.mouse_control_active = False
        self.v_sign_holding = False
        self.v_sign_start_time = None
        self.v_sign_duration = 5.0
        self.prev_mouse_pos = None
        self.pending_mouse_pos = None
        self.mouse_exited = False
        self.smooth_x = 0.0
        self.smooth_y = 0.0
        self.smooth_factor = 0.5
        self.v_miss_count = 0
        self.v_miss_tolerance = 5

        self.fps_start_time = cv2.getTickCount()
        self.fps_frame_count = 0
        self.current_fps = 0

        print("手势控制器已启动:")
        print("- 先握拳激活 → 再伸出食指向右: PPT下一页 / 音乐下一首 / 右方向键")
        print("- 先握拳激活 → 再伸出食指向左: PPT上一页 / 音乐上一首 / 左方向键")
        print("- 先握拳激活 → 伸出中指向左: 方向键向下")  # <--- 新增提示
        print("- 握拳: 激活控制 / 选择/暂停")
        print("- 握拳后张开五指: 截图")
        print("- 握拳后伸出小拇指: 音乐播放/暂停")
        print("- 握拳后食指向上: 方向键上")
        print("- 握拳后保持食指+中指5秒: 进入鼠标控制模式")
        print("- 鼠标模式: 食指+中指移动鼠标, 收回则退出")
        print("- 收回食指后可再次触发")
        print("- 按 'q' 退出")

    def normalize_landmarks(self, landmark_list):
        wrist = landmark_list[0]
        scale = 0.0
        for lm in landmark_list:
            dist = ((lm.x - wrist.x)**2 + (lm.y - wrist.y)**2)**0.5
            scale = max(scale, dist)
        
        if scale < 0.001:
            scale = 1.0
        
        normalized = []
        for lm in landmark_list:
            normalized.append({
                'x': (lm.x - wrist.x) / scale,
                'y': (lm.y - wrist.y) / scale,
                'z': (lm.z - wrist.z) / scale
            })
        return normalized

    def _on_result(self, result, output_image, timestamp):
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                self.hand_landmarks_to_draw = hand_landmarks
                gesture = self.detect_gesture(self.frame, hand_landmarks)
                if gesture:
                    self.latest_gesture = gesture

    def calculate_finger_state(self, landmark_list):
        fingers = []

        thumb_tip = landmark_list[4]
        thumb_ip = landmark_list[3]
        fingers.append(thumb_tip.x < thumb_ip.x)

        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        for tip, pip in zip(finger_tips, finger_pips):
            fingers.append(landmark_list[tip].y < landmark_list[pip].y)

        return fingers

    def is_fist_closed(self, fingers):
        return all(fingers)

    def is_palm_closed(self, landmark_list):
        fingers = self.calculate_finger_state(landmark_list)
        if any(fingers[1:]):
            return False

        palm_center_x = (landmark_list[0].x + landmark_list[9].x) / 2
        palm_center_y = (landmark_list[0].y + landmark_list[9].y) / 2
        
        tips = [8, 12, 16, 20]
        for tip in tips:
            dist = ((landmark_list[tip].x - palm_center_x)**2 + (landmark_list[tip].y - palm_center_y)**2)**0.5
            if dist > 0.15:
                return False
        
        return True

    def is_palm_open(self, landmark_list):
        fingers = self.calculate_finger_state(landmark_list)
        if not all(fingers[1:]):
            return False

        tips = [8, 12, 16, 20]
        wrist = landmark_list[0]
        mcp_x = (landmark_list[5].x + landmark_list[17].x) / 2
        mcp_y = (landmark_list[5].y + landmark_list[17].y) / 2

        for tip in tips:
            dist = ((landmark_list[tip].x - mcp_x)**2 + (landmark_list[tip].y - mcp_y)**2)**0.5
            if dist < 0.08:
                return False

        return True

    def is_index_finger_only(self, fingers):
        return fingers[1] and not fingers[0] and not fingers[2] and not fingers[3] and not fingers[4]

    # ==================== 新增：仅中指伸直 ====================
    def is_middle_finger_only(self, fingers):
        return fingers[2] and not fingers[0] and not fingers[1] and not fingers[3] and not fingers[4]

    def is_thumb_only(self, fingers):
        return fingers[0] and not fingers[1] and not fingers[2] and not fingers[3] and not fingers[4]

    def is_pinky_only(self, fingers):
        if not fingers[4]:
            return False
        if fingers[1] or fingers[2] or fingers[3]:
            return False
        return True

    def is_v_sign(self, fingers):
        if not (fingers[1] and fingers[2]):
            return False
        if fingers[3] or fingers[4]:
            return False
        return True

    def is_index_up(self, landmark_list, fingers):
        if not fingers[1]:
            return False
        if fingers[2] or fingers[3] or fingers[4]:
            return False
        index_tip = landmark_list[8]
        index_mcp = landmark_list[5]
        dy = index_mcp.y - index_tip.y
        dx = abs(index_tip.x - index_mcp.x)
        return dy > 0.1 and dy > dx * 1.5

    def is_index_extended(self, landmark_list, fingers):
        if not fingers[1] or any(fingers[2:5]):
            return False
        
        index_tip = landmark_list[8]
        index_mcp = landmark_list[5]
        
        index_extended_dist = ((index_tip.x - index_mcp.x)**2 + (index_tip.y - index_mcp.y)**2)**0.5
        
        return index_extended_dist > 0.15
    
    def is_index_right(self, landmark_list, fingers):
        if not self.is_index_extended(landmark_list, fingers):
            return False
        
        index_tip = landmark_list[8]
        wrist = landmark_list[0]
        
        if fingers[0]:
            return False
        
        dx = index_tip.x - wrist.x
        dy = abs(index_tip.y - wrist.y)
        return dx > 0.1 and dx > dy
    
    def is_index_left(self, landmark_list, fingers):
        if not self.is_index_extended(landmark_list, fingers):
            return False
        
        index_tip = landmark_list[8]
        wrist = landmark_list[0]
        
        dx = wrist.x - index_tip.x
        dy = abs(index_tip.y - wrist.y)
        return dx > 0.1 and dx > dy

    # ==================== 新增：中指向左判断（完全仿照食指向左逻辑） ====================
    def is_middle_extended(self, landmark_list, fingers):
        if not fingers[2] or any([fingers[1], fingers[3], fingers[4]]):
            return False
        
        middle_tip = landmark_list[12]
        middle_mcp = landmark_list[9]
        
        middle_extended_dist = ((middle_tip.x - middle_mcp.x)**2 + (middle_tip.y - middle_mcp.y)**2)**0.5
        return middle_extended_dist > 0.15

    def is_middle_left(self, landmark_list, fingers):
        if not self.is_middle_extended(landmark_list, fingers):
            return False
        
        middle_tip = landmark_list[12]
        wrist = landmark_list[0]
        
        dx = wrist.x - middle_tip.x
        dy = abs(middle_tip.y - wrist.y)
        return dx > 0.1 and dx > dy

    def get_stable_gesture(self, gesture):
        self.gesture_history.append(gesture)
        if len(self.gesture_history) > self.history_window_size:
            self.gesture_history.pop(0)
        
        gesture_counts = {}
        for g in self.gesture_history:
            if g:
                action = g[0] if isinstance(g, tuple) else g
                gesture_counts[action] = gesture_counts.get(action, 0) + 1
        
        if gesture_counts:
            max_count = max(gesture_counts.values())
            if max_count >= self.history_window_size * 0.6:
                return max(gesture_counts, key=gesture_counts.get)
        return None

    def can_trigger_action(self, action):
        now = cv2.getTickCount() / cv2.getTickFrequency()
        last_time = self.last_action_time.get(action, 0)
        if now - last_time >= self.action_cooldown:
            self.last_action_time[action] = now
            return True
        return False

    def take_screenshot(self):
        screenshot = pyautogui.screenshot()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.screenshot_dir}/screenshot_{timestamp}.png"
        screenshot.save(filename)
        return filename

    def draw_landmarks(self, frame, hand_landmarks):
        hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        hand_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z) for lm in hand_landmarks
        ])
        solutions.drawing_utils.draw_landmarks(
            frame,
            hand_landmarks_proto,
            solutions.hands.HAND_CONNECTIONS,
            solutions.drawing_styles.get_default_hand_landmarks_style(),
            solutions.drawing_styles.get_default_hand_connections_style()
        )

    def detect_gesture(self, frame, hand_landmarks):
        if not hand_landmarks:
            if self.mouse_control_active or self.v_sign_holding:
                self.mouse_control_active = False
                self.v_sign_holding = False
                self.v_sign_start_time = None
                self.prev_mouse_pos = None
                self.pending_mouse_pos = None
                self.v_miss_count = 0
                self.mouse_exited = True
            self.is_active = False
            self.index_triggered = False
            return None

        landmark_list = hand_landmarks
        fingers = self.calculate_finger_state(landmark_list)

        normalized = self.normalize_landmarks(landmark_list)

        current_fist = self.is_palm_closed(landmark_list)
        current_palm_open = self.is_palm_open(landmark_list)
        current_v_sign = self.is_v_sign(fingers)

        current_index_right = self.is_index_right(landmark_list, fingers)
        current_index_left = self.is_index_left(landmark_list, fingers)
        current_middle_left = self.is_middle_left(landmark_list, fingers)  # <--- 新增
        
        gesture = None

        if self.mouse_control_active:
            if current_v_sign:
                self.v_miss_count = 0
                index_tip = landmark_list[8]
                screen_w, screen_h = pyautogui.size()
                raw_x = index_tip.x * screen_w
                raw_y = index_tip.y * screen_h
                self.smooth_x += (raw_x - self.smooth_x) * self.smooth_factor
                self.smooth_y += (raw_y - self.smooth_y) * self.smooth_factor
                self.pending_mouse_pos = (int(self.smooth_x), int(self.smooth_y))
                gesture = ("mouse_control", None)
                return gesture
            else:
                self.v_miss_count += 1
                if self.v_miss_count >= self.v_miss_tolerance:
                    self.mouse_control_active = False
                    self.v_sign_holding = False
                    self.v_sign_start_time = None
                    self.prev_mouse_pos = None
                    self.pending_mouse_pos = None
                    self.v_miss_count = 0
                    self.mouse_exited = True
                    self.gesture_history.clear()
                else:
                    gesture = ("mouse_control", None)
                    return gesture

        if current_fist:
            self.fist_counter = self.fist_memory
            self.v_sign_holding = False
            self.v_sign_start_time = None

        if self.fist_counter > 0 and current_v_sign and not self.mouse_control_active:
            now = cv2.getTickCount() / cv2.getTickFrequency()
            if not self.v_sign_holding:
                self.v_sign_holding = True
                self.v_sign_start_time = now
            elapsed = now - self.v_sign_start_time
            if elapsed >= self.v_sign_duration:
                self.mouse_control_active = True
                self.v_sign_holding = False
                self.v_sign_start_time = None
                self.is_active = False
                self.index_triggered = False
                self.gesture_history.clear()
                print("进入鼠标控制模式!")
                return ("enter_mouse_control", None)
            else:
                return ("v_sign_holding", elapsed)
        elif self.v_sign_holding and not current_v_sign:
            self.v_sign_holding = False
            self.v_sign_start_time = None

        if self.fist_counter > 0 and current_palm_open:
            if self.can_trigger_action("screenshot"):
                gesture = ("screenshot", None)
                self.is_active = False
                self.index_triggered = False
                self.reset_counter = 0
                self.gesture_history.clear()

        if self.fist_counter > 0 and self.is_pinky_only(fingers):
            if self.can_trigger_action("music_pause"):
                gesture = ("music_pause", None)
                self.is_active = False
                self.index_triggered = False
                self.reset_counter = 0
                self.gesture_history.clear()

        if self.fist_counter > 0 and self.is_index_up(landmark_list, fingers):
            if self.can_trigger_action("key_up"):
                gesture = ("key_up", None)
                self.is_active = False
                self.index_triggered = False
                self.reset_counter = 0
                self.gesture_history.clear()

        self.fist_counter = max(0, self.fist_counter - 1)
        self.was_fist = current_fist

        if current_fist:
            self.is_active = True
            self.index_triggered = False
            self.reset_counter = 0
            if self.can_trigger_action("fist_select"):
                gesture = ("fist_select", "选择/暂停")
        elif self.is_active:
            if current_index_right and not self.index_triggered:
                if self.can_trigger_action("next_page"):
                    gesture = ("next_page", None)
                    self.index_triggered = True
                    self.reset_counter = 0
            elif current_index_left and not self.index_triggered:
                if self.can_trigger_action("prev_page"):
                    gesture = ("prev_page", None)
                    self.index_triggered = True
                    self.reset_counter = 0
            # ==================== 新增：中指向左 → 方向键下 ====================
            elif current_middle_left and not self.index_triggered:
                if self.can_trigger_action("key_down"):
                    gesture = ("key_down", None)
                    self.index_triggered = True
                    self.reset_counter = 0
            elif not current_index_right and not current_index_left and not current_middle_left:
                self.reset_counter += 1
                if self.reset_counter >= self.reset_threshold:
                    self.index_triggered = False
                    self.reset_counter = 0
            else:
                self.reset_counter = 0

        if gesture:
            stable_gesture = self.get_stable_gesture(gesture)
            if stable_gesture:
                return gesture
        else:
            self.get_stable_gesture(None)

        return gesture

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        while True:
            success, frame = cap.read()
            if not success:
                break

            self.frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
            self.detector.detect_async(mp_image, timestamp_ms)

            self.fps_frame_count += 1
            elapsed = (cv2.getTickCount() - self.fps_start_time) / cv2.getTickFrequency()
            if elapsed >= 1.0:
                self.current_fps = self.fps_frame_count / elapsed
                self.fps_frame_count = 0
                self.fps_start_time = cv2.getTickCount()

            if self.hand_landmarks_to_draw:
                self.draw_landmarks(self.frame, self.hand_landmarks_to_draw)

            cv2.putText(self.frame, f"FPS: {self.current_fps:.1f}", (10, 30),
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(self.frame, "Gesture: ", (10, 60),
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            if self.latest_gesture:
                action, data = self.latest_gesture
                text_color = (0, 255, 0)
                
                if action == "next_page":
                    print("PPT下一页 / 音乐下一首 / 右方向键")
                    pyautogui.press('pagedown')
                    pyautogui.press('nexttrack')
                    pyautogui.press('right')
                    gesture_text = "Next Page / Next Track / Right"
                elif action == "prev_page":
                    print("PPT上一页 / 音乐上一首 / 左方向键")
                    pyautogui.press('pageup')
                    pyautogui.press('prevtrack')
                    pyautogui.press('left')
                    gesture_text = "Previous Page / Prev Track / Left"
                elif action == "key_down":  # <--- 新增
                    print("方向键向下")
                    pyautogui.press('down')
                    gesture_text = "Key Down"
                    text_color = (200, 100, 255)
                elif action == "fist_select":
                    print("检测到握拳 - 选择/暂停")
                    gesture_text = "Fist - Select/Pause"
                elif action == "screenshot":
                    filename = self.take_screenshot()
                    print(f"截图已保存: {filename}")
                    gesture_text = "Screenshot!"
                    text_color = (0, 200, 255)
                elif action == "music_pause":
                    print("音乐播放/暂停")
                    pyautogui.press('playpause')
                    gesture_text = "Music Play/Pause"
                    text_color = (255, 200, 0)
                elif action == "key_up":
                    print("方向键上")
                    pyautogui.press('up')
                    gesture_text = "Key Up"
                    text_color = (200, 100, 255)
                elif action == "enter_mouse_control":
                    gesture_text = "Mouse Control ON"
                    text_color = (0, 255, 255)
                elif action == "v_sign_holding":
                    remaining = max(0, self.v_sign_duration - data)
                    gesture_text = f"Hold... {remaining:.1f}s"
                    text_color = (255, 255, 0)
                elif action == "mouse_control":
                    gesture_text = "Mouse Moving"
                    text_color = (0, 255, 255)
                else:
                    gesture_text = "Unknown"

                cv2.putText(self.frame, gesture_text, (140, 60),
                          cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)

                cv2.putText(self.frame, f"Action: {action}", (50, 100),
                          cv2.FONT_HERSHEY_SIMPLEX, 1.5, text_color, 3)
                
                self.latest_gesture = None

            if self.pending_mouse_pos is not None:
                tx, ty = self.pending_mouse_pos
                self.pending_mouse_pos = None
                try:
                    pyautogui.moveTo(tx, ty)
                except Exception:
                    pass

            if self.mouse_exited:
                self.mouse_exited = False
                print("已退出鼠标控制模式")

            if self.mouse_control_active:
                cv2.putText(self.frame, "MOUSE CONTROL ACTIVE", (10, 440),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(self.frame, "V-sign to move / Other to exit", (10, 470),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 200), 1)

            cv2.imshow("Gesture Controller", self.frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    controller = GestureController()
    controller.run()