import cv2
import numpy as np
import random
import time

BACKGROUND_PATH = "background.png"

DIRECTIONS = ["up", "down", "left", "right"]

HOLE_CENTERS = [
    (170, 210), (370, 210), (570, 210),
    (170, 370), (370, 370), (570, 370),
    (170, 530), (370, 530), (570, 530),
]


class Mole:
    __slots__ = ('hole_index', 'direction', 'spawn_time', 'lifetime', 'hit', 'hit_time', 'show_duration')

    def __init__(self, hole_index):
        self.hole_index = hole_index
        self.direction = random.choice(DIRECTIONS)
        self.spawn_time = time.time()
        self.lifetime = 3.0
        self.hit = False
        self.hit_time = None
        self.show_duration = 0.3

    def is_expired(self):
        return time.time() - self.spawn_time > self.lifetime

    def is_hit_anim_done(self):
        return self.hit and (time.time() - self.hit_time > self.show_duration)

    def time_progress(self):
        return max(0.0, 1.0 - (time.time() - self.spawn_time) / self.lifetime)


class WhackMoleGame:
    # 按键 → 方向映射（Windows keycode）
    _KEY_MAP = {
        2490368: "up", 0x26: "up",    # ↑ / VK_UP
        2621440: "down", 0x28: "down",  # ↓ / VK_DOWN
        2424832: "left", 0x25: "left",  # ← / VK_LEFT
        2555904: "right", 0x27: "right", # → / VK_RIGHT
    }
    _KEY_MAP_WASD = {
        ord('w'): "up", ord('s'): "down",
        ord('a'): "left", ord('d'): "right",
    }

    def __init__(self, bg_path=BACKGROUND_PATH):
        self.bg_original = cv2.imread(bg_path)
        if self.bg_original is None:
            raise FileNotFoundError(f"背景图片未找到: {bg_path}")
        self.screen_h, self.screen_w = self.bg_original.shape[:2]

        # 预计算半透明遮罩（start/game_over 共用，避免每帧 copy+addWeighted）
        self._overlay = np.zeros_like(self.bg_original)
        cv2.rectangle(self._overlay, (0, 0), (self.screen_w, self.screen_h), (0, 0, 0), -1)

        # 预计算箭头三角形模板（相对于 (0,0) 的偏移）
        s = 15
        self._arrow_templates = {
            "up":    np.array([[0, -s], [-s, s], [s, s]], dtype=np.int32),
            "down":  np.array([[0, s], [-s, -s], [s, -s]], dtype=np.int32),
            "left":  np.array([[-s, 0], [s, -s], [s, s]], dtype=np.int32),
            "right": np.array([[s, 0], [-s, -s], [-s, s]], dtype=np.int32),
        }

        self.moles = {}
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.hit_count = 0
        self.miss_count = 0
        self.level = 1
        self.game_duration = 60
        self.start_time = None
        self.game_over = False
        self.game_started = False

        self.spawn_interval = 1.5
        self.min_spawn_interval = 0.5
        self.last_spawn_time = 0

        self.feedback_text = None
        self.feedback_color = (0, 255, 0)
        self.feedback_time = 0
        self.feedback_duration = 0.8

        self.last_hit_hole = None
        self.last_hit_time = 0

    def reset(self):
        self.moles.clear()
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.hit_count = 0
        self.miss_count = 0
        self.level = 1
        self.game_over = False
        self.start_time = time.time()
        self.last_spawn_time = time.time()
        self.spawn_interval = 1.5
        self.feedback_text = None
        self.last_hit_hole = None

    def spawn_mole(self):
        if len(self.moles) >= 9:
            return
        occupied = set(self.moles)
        hole_idx = random.choice([i for i in range(9) if i not in occupied])
        self.moles[hole_idx] = Mole(hole_idx)

    def draw_mole_on_frame(self, frame, mole, cx, cy):
        if mole.hit:
            body_color = (50, 200, 255)
            outline_color = (30, 150, 200)
        else:
            body_color = (100, 150, 210)
            outline_color = (60, 100, 160)

        cv2.ellipse(frame, (cx, cy - 10), (50, 45), 0, 0, 360, body_color, -1)
        cv2.ellipse(frame, (cx, cy - 10), (50, 45), 0, 0, 360, outline_color, 2)

        cv2.circle(frame, (cx - 15, cy - 25), 8, (255, 255, 255), -1)
        cv2.circle(frame, (cx + 15, cy - 25), 8, (255, 255, 255), -1)
        cv2.circle(frame, (cx - 15, cy - 25), 4, (30, 30, 30), -1)
        cv2.circle(frame, (cx + 15, cy - 25), 4, (30, 30, 30), -1)

        cv2.ellipse(frame, (cx, cy - 12), (8, 6), 0, 0, 360, (80, 100, 140), -1)

        if not mole.hit:
            # 用预计算模板 + 偏移生成箭头顶点
            arrow_y = cy - 75
            pts = self._arrow_templates[mole.direction].copy()
            pts[:, 0] += cx
            pts[:, 1] += arrow_y
            cv2.fillPoly(frame, [pts], (0, 0, 255))
            cv2.polylines(frame, [pts], True, (0, 0, 180), 1)

            progress = mole.time_progress()
            bar_x = cx - 30
            bar_y = cy - 95
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + 60, bar_y + 5), (50, 50, 50), -1)
            fill_w = int(60 * progress)
            bar_color = (0, 255, 0) if progress > 0.5 else (0, 255, 255) if progress > 0.25 else (0, 0, 255)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + 5), bar_color, -1)
        else:
            cv2.putText(frame, "+1", (cx - 15, cy - 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    def draw_hud(self, frame):
        cv2.putText(frame, str(self.score), (85, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        remaining = max(0, self.game_duration - (time.time() - self.start_time))
        cv2.putText(frame, f"{int(remaining)}s", (790, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        cv2.putText(frame, f"Combo:{self.combo}", (10, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
        cv2.putText(frame, f"Level:{self.level}", (10, 155),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if self.feedback_text and time.time() - self.feedback_time < self.feedback_duration:
            alpha = 1.0 - (time.time() - self.feedback_time) / self.feedback_duration
            font_scale = 1.0 + 0.3 * alpha
            cv2.putText(frame, self.feedback_text,
                        (self.screen_w // 2 - 60, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, self.feedback_color, 2)

    def draw_start_screen(self, frame):
        cv2.addWeighted(self._overlay, 0.5, frame, 0.5, 0, frame)

        cv2.putText(frame, "Whack-A-Mole", (self.screen_w // 2 - 200, self.screen_h // 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 255), 3)

        rules = [
            "Moles show a direction arrow!",
            "Press the matching arrow key to whack!",
            "Faster = more points!",
            "",
            "Press SPACE to start!",
        ]
        for i, line in enumerate(rules):
            cv2.putText(frame, line, (self.screen_w // 2 - 220, self.screen_h // 2 - 20 + i * 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    def draw_game_over_screen(self, frame):
        cv2.addWeighted(self._overlay, 0.5, frame, 0.5, 0, frame)

        cv2.putText(frame, "TIME'S UP!", (self.screen_w // 2 - 150, self.screen_h // 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 100, 255), 3)

        stats = [
            f"Score: {self.score}",
            f"Hits: {self.hit_count}",
            f"Missed: {self.miss_count}",
            f"Max Combo: {self.max_combo}",
            f"Level: {self.level}",
        ]
        for i, line in enumerate(stats):
            cv2.putText(frame, line, (self.screen_w // 2 - 100, self.screen_h // 2 - 40 + i * 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.putText(frame, "Press SPACE to restart!", (self.screen_w // 2 - 160, self.screen_h // 2 + 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    def show_feedback(self, text, color):
        self.feedback_text = text
        self.feedback_color = color
        self.feedback_time = time.time()

    def try_whack(self, direction):
        for hole_idx, mole in self.moles.items():
            if mole.hit or mole.direction != direction:
                continue
            now = time.time()
            mole.hit = True
            mole.hit_time = now
            elapsed = now - mole.spawn_time
            time_bonus = max(0, int((mole.lifetime - elapsed) / mole.lifetime * 50))
            self.combo += 1
            combo_bonus = min(self.combo - 1, 10) * 10
            total = 100 + time_bonus + combo_bonus
            self.score += total
            self.hit_count += 1
            if self.combo > self.max_combo:
                self.max_combo = self.combo
            self.last_hit_hole = hole_idx
            self.last_hit_time = now
            self.show_feedback(f"HIT! +{total}", (0, 255, 0))
            return
        self.combo = 0

    def update(self):
        now = time.time()
        elapsed = now - self.start_time
        if elapsed >= self.game_duration:
            self.game_over = True
            return

        self.level = 1 + int(elapsed / 15)

        current_interval = max(self.min_spawn_interval,
                               self.spawn_interval - self.level * 0.1)
        if now - self.last_spawn_time > current_interval:
            self.spawn_mole()
            self.last_spawn_time = now

        # 一次遍历同时收集过期和动画结束的地鼠
        to_remove = []
        for hole_idx, mole in self.moles.items():
            if mole.hit:
                if mole.is_hit_anim_done():
                    to_remove.append(hole_idx)
            elif now - mole.spawn_time > mole.lifetime:
                to_remove.append(hole_idx)
                self.miss_count += 1
                self.combo = 0
        for hole_idx in to_remove:
            del self.moles[hole_idx]

    def render(self):
        frame = self.bg_original.copy()

        if self.last_hit_hole is not None and time.time() - self.last_hit_time < 0.3:
            cx, cy = HOLE_CENTERS[self.last_hit_hole]
            cv2.circle(frame, (cx, cy - 10), 60, (0, 255, 0), 3)

        for hole_idx, mole in self.moles.items():
            cx, cy = HOLE_CENTERS[hole_idx]
            self.draw_mole_on_frame(frame, mole, cx, cy)

        if self.start_time:
            self.draw_hud(frame)

        return frame

    def run(self):
        print("=" * 40)
        print("  打地鼠游戏 (键盘版)")
        print("=" * 40)
        print("玩法:")
        print("  - 地鼠头上会显示方向箭头")
        print("  - 按对应方向键(↑↓←→)打地鼠")
        print("  - 连续命中可获得连击加分")
        print("  - 限时60秒")
        print("  - 空格键 开始/重新开始")
        print("  - 按 'q' 退出")
        print("=" * 40)

        while True:
            if not self.game_started:
                frame = self.render()
                self.draw_start_screen(frame)
                cv2.imshow("Whack-A-Mole", frame)
                key = cv2.waitKeyEx(30)
                if cv2.getWindowProperty("Whack-A-Mole", cv2.WND_PROP_VISIBLE) < 1:
                    break
                key_low = key & 0xFF
                if key_low == ord(' ') or key == ord(' '):
                    self.game_started = True
                    self.reset()
                elif key_low == ord('q') or key == ord('q'):
                    break
                continue

            if self.game_over:
                frame = self.render()
                self.draw_game_over_screen(frame)
                cv2.imshow("Whack-A-Mole", frame)
                key = cv2.waitKeyEx(30)
                if cv2.getWindowProperty("Whack-A-Mole", cv2.WND_PROP_VISIBLE) < 1:
                    break
                key_low = key & 0xFF
                if key_low == ord(' ') or key == ord(' '):
                    self.reset()
                elif key_low == ord('q') or key == ord('q'):
                    break
                continue

            self.update()
            frame = self.render()
            cv2.imshow("Whack-A-Mole", frame)
            key = cv2.waitKeyEx(30)
            if cv2.getWindowProperty("Whack-A-Mole", cv2.WND_PROP_VISIBLE) < 1:
                break
            key_low = key & 0xFF

            if key_low == ord('q'):
                break
            direction = self._KEY_MAP.get(key) or self._KEY_MAP_WASD.get(key_low)
            if direction:
                self.try_whack(direction)

        cv2.destroyAllWindows()


if __name__ == "__main__":
    game = WhackMoleGame()
    game.run()
