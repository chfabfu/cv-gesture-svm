"""
gesture_detector.py — 手部检测与手势分类

本模块是手势识别系统的核心检测组件，负责：
1. 使用 MediaPipe HandLandmarker 从摄像头画面中检测手部
2. 提取21个手部关键点坐标
3. 调用SVM分类器对手势进行识别

架构设计：
  GestureDetector（本模块）
  ├── MediaPipe HandLandmarker: 负责手部检测和关键点提取
  └── GestureMLClassifier: 负责手势分类（SVM）

数据流：
  摄像头帧 → MediaPipe检测 → 21个关键点 → SVM分类 → 手势名称

依赖关系：
  - mediapipe: 提供手部检测能力
  - gesture_ml.py: 提供SVM分类器
  - utils.py: 提供关键点归一化函数

使用示例：
    detector = GestureDetector(ml_model_path="path/to/model.pkl")
    detector.detect(frame)  # 异步检测
    landmarks = detector.landmarks  # 获取关键点
    gesture = detector.classify(landmarks)  # 分类手势
"""
import os
import threading
import time
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from .utils import normalize_landmarks

# MediaPipe手部检测模型下载地址
# 使用float16版本，平衡精度和性能
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def _ensure_ascii_path(path):
    """确保路径为ASCII格式，MediaPipe C++后端不支持非ASCII路径。

    MediaPipe的C++后端无法处理包含中文等非ASCII字符的路径。
    如果路径包含非ASCII字符，将模型文件复制到临时目录。

    Args:
        path: 原始路径

    Returns:
        str: ASCII兼容的路径（原始路径或临时路径）

    注意：
        这是一个兼容性问题的解决方案，如果MediaPipe修复了这个问题，可以删除此函数。
    """
    try:
        path.encode('ascii')
        return path
    except UnicodeEncodeError:
        import shutil
        import tempfile
        tmp_dir = os.path.join(tempfile.gettempdir(), "gesture_mediapipe")
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_path = os.path.join(tmp_dir, "hand_landmarker.task")
        # 只在源文件更新时才复制，避免重复复制
        if not os.path.exists(tmp_path) or os.path.getmtime(path) > os.path.getmtime(tmp_path):
            shutil.copy2(path, tmp_path)
        return tmp_path


def download_model(model_path):
    """下载MediaPipe手部检测模型。

    如果模型文件不存在，从Google Cloud Storage下载。
    模型文件约7.8MB，首次运行时会自动下载。

    Args:
        model_path: 模型文件保存路径
    """
    if not os.path.exists(model_path):
        print("正在下载手部检测模型...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print("模型下载完成!")


class GestureDetector:
    """手部检测器，整合MediaPipe检测和SVM分类功能。

    主要职责：
    1. 使用MediaPipe HandLandmarker检测手部关键点
    2. 提供异步检测接口，不阻塞主线程
    3. 调用SVM分类器识别手势

    属性：
        landmarks: 最近一次检测到的21个手部关键点（线程安全）
        detector: MediaPipe HandLandmarker实例
        _ml_classifier: SVM手势分类器实例

    线程安全：
        - MediaPipe使用异步检测，结果通过回调函数更新
        - landmarks属性使用锁保护，确保线程安全

    使用流程：
        1. 创建GestureDetector实例
        2. 调用detect(frame)进行异步检测
        3. 读取landmarks属性获取检测结果
        4. 调用classify(landmarks)进行手势分类
    """

    def __init__(self, model_path="hand_landmarker.task", num_hands=1,
                 min_detection_confidence=0.7, min_tracking_confidence=0.5,
                 ml_model_path=None):
        """初始化手势检测器。

        Args:
            model_path: MediaPipe手部检测模型路径（.task文件）
                       如果不存在会自动下载
            num_hands: 同时检测的手部数量，默认为1
                      增加此值会降低性能
            min_detection_confidence: 最小检测置信度（0-1）
                                     低于此值的手部检测结果会被过滤
                                     默认0.7，可根据环境光线调整
            min_tracking_confidence: 最小跟踪置信度（0-1）
                                    低于此值时会重新检测而非跟踪
                                    默认0.5，可根据稳定性需求调整
            ml_model_path: SVM分类器模型路径（.pkl文件）
                          如果为None，使用默认路径
        """
        # 下载MediaPipe模型（如果不存在）
        download_model(model_path)

        # 处理非ASCII路径问题
        model_path = _ensure_ascii_path(model_path)

        # 配置MediaPipe HandLandmarker
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.LIVE_STREAM,  # 使用实时流模式
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            result_callback=self._on_result,  # 异步回调函数
        )

        # 创建HandLandmarker实例
        self.detector = vision.HandLandmarker.create_from_options(options)

        # 线程安全的关键点存储
        self._landmarks = None
        self._lock = threading.Lock()

        # 初始化SVM分类器
        self._ml_classifier = None
        from .gesture_ml import GestureMLClassifier
        self._ml_classifier = GestureMLClassifier(model_path=ml_model_path)

        # 输出分类器状态
        if self._ml_classifier.available:
            print("手势分类: SVM模式")
        else:
            print("手势分类: SVM模型未找到，请先录入并训练")

    @property
    def landmarks(self):
        """获取最近一次检测到的手部关键点。

        Returns:
            list或None: 21个手部关键点，每个包含x, y, z坐标
                       如果未检测到手部，返回None

        线程安全：
            使用锁保护，确保在异步检测和主线程之间安全访问
        """
        with self._lock:
            return self._landmarks

    @landmarks.setter
    def landmarks(self, value):
        """设置手部关键点（由MediaPipe回调函数调用）。

        Args:
            value: 21个手部关键点，或None表示未检测到手部
        """
        with self._lock:
            self._landmarks = value

    def _on_result(self, result, output_image, timestamp):
        """MediaPipe异步检测回调函数。

        当MediaPipe完成一帧的检测后，会自动调用此函数。
        将检测到的手部关键点存储到self.landmarks属性中。

        Args:
            result: MediaPipe检测结果，包含hand_landmarks列表
            output_image: 输出图像（未使用）
            timestamp: 时间戳（未使用）
        """
        if result.hand_landmarks:
            # 取第一个检测到的手（单手模式）
            self.landmarks = result.hand_landmarks[0]
        else:
            self.landmarks = None

    def detect(self, frame):
        """对手部进行异步检测。

        调用MediaPipe的detect_async方法，在后台线程中进行检测。
        检测完成后会自动调用_on_result回调函数更新landmarks。

        Args:
            frame: RGB格式的摄像头画面（numpy数组）
                  注意：必须是RGB格式，不是BGR格式

        性能说明：
            - 异步检测不会阻塞主线程
            - 检测结果在下一帧读取landmarks时可用
            - 建议每30ms调用一次（约33fps）
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        ts = int(time.time() * 1000)  # 使用毫秒时间戳
        self.detector.detect_async(mp_image, ts)

    def close(self):
        """关闭MediaPipe检测器，释放资源。

        应在程序退出前调用，避免资源泄漏。
        """
        self.detector.close()

    # 类变量，跨实例共享，用于控制调试输出频率
    # 每30帧输出一次调试信息，避免刷屏
    _classify_debug_count = 0

    def classify(self, landmarks):
        """对手部关键点进行分类，返回手势名称。

        分类流程：
        1. 检查关键点是否存在
        2. 检查SVM分类器是否可用
        3. 调用SVM分类器进行预测
        4. 每30帧输出调试信息

        Args:
            landmarks: MediaPipe输出的21个手部关键点

        Returns:
            str或None: 手势名称（如"index_right"），以下情况返回None：
                      - 未检测到手部
                      - SVM模型未加载
                      - 置信度不足

        调试输出：
            每30帧输出一次识别结果和置信度，用于监控分类效果
        """
        # 检查关键点是否存在
        if not landmarks:
            return None

        # 检查SVM分类器是否可用
        if not self._ml_classifier or not self._ml_classifier.available:
            return None

        # 调用SVM分类器进行预测
        result, confidence = self._ml_classifier.classify_with_confidence(landmarks)

        # 控制调试输出频率（每30帧输出一次）
        GestureDetector._classify_debug_count += 1

        if result:
            # 识别成功
            if GestureDetector._classify_debug_count % 30 == 1:
                print(f"  [SVM] 识别: {result} (置信度: {confidence:.2f})")
            return result
        else:
            # 置信度不足
            if GestureDetector._classify_debug_count % 30 == 1:
                print(f"  [SVM] 置信度不足 ({confidence:.2f} < 0.6)")
            return None
