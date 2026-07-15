"""
gesture_ml.py — ML 手势分类器（SVM）

本模块实现基于SVM的手势分类功能，用于将MediaPipe检测到的手部关键点
转换为具体的手势名称（如握拳、张开、V手势等）。

工作流程：
  1. 加载由 data_manager.train_model 训练的 joblib 模型
  2. 接收MediaPipe输出的21个手部关键点
  3. 调用 normalize_landmarks 进行归一化处理
  4. 使用SVM模型预测手势类别和置信度
  5. 低于置信度阈值(0.6)时返回None，避免误识别

模型文件结构:
  profiles/{name}/gesture_classifier.pkl  — sklearn SVM Pipeline 模型（包含StandardScaler和SVC）
  profiles/{name}/gesture_labels.csv      — 标签名称列表（每行一个，如fist, palm_open等）

依赖关系：
  - utils.py: 提供 normalize_landmarks 函数进行关键点归一化
  - data_manager.py: 提供 train_model 函数训练模型
"""
import os
import numpy as np

from .utils import normalize_landmarks


class GestureMLClassifier:
    """SVM手势分类器，用于将手部关键点转换为手势名称。

    主要功能：
    - 加载预训练的SVM模型
    - 对手部关键点进行分类预测
    - 提供置信度评估，过滤低置信度结果

    使用示例：
        classifier = GestureMLClassifier(model_path="path/to/model.pkl")
        if classifier.available:
            gesture_name = classifier.classify(landmarks)
            if gesture_name:
                print(f"识别到手势: {gesture_name}")
    """

    def __init__(self, model_path=None, confidence_threshold=0.6):
        """初始化SVM分类器。

        Args:
            model_path: 模型文件路径（.pkl文件）
                       如果为None，使用默认路径 hand/model/gesture_classifier.pkl
            confidence_threshold: 置信度阈值（0-1之间）
                                 低于此阈值的预测结果将返回None
                                 默认值0.6，可根据实际准确率调整
        """
        self.model = None
        self.labels = None
        self.confidence_threshold = confidence_threshold
        self._load(model_path)

    def _load(self, model_path):
        """加载SVM模型和标签文件。

        模型加载流程：
        1. 确定模型文件路径（使用参数或默认路径）
        2. 加载joblib格式的SVM Pipeline模型
        3. 加载对应的标签文件（gesture_labels.csv）
        4. 输出模型信息用于调试

        Args:
            model_path: 模型文件路径，如果为None使用默认路径
        """
        try:
            import joblib

            # 如果未指定模型路径，使用默认路径
            if model_path is None:
                model_path = os.path.join(os.path.dirname(__file__), "model", "gesture_classifier.pkl")

            # 标签文件与模型文件在同一目录
            label_path = os.path.join(os.path.dirname(model_path), "gesture_labels.csv")

            # 检查模型文件是否存在
            if not os.path.exists(model_path):
                return

            # 加载SVM Pipeline模型（包含StandardScaler和SVC）
            self.model = joblib.load(model_path)

            # 加载标签文件，用于将预测索引转换为手势名称
            if os.path.exists(label_path):
                with open(label_path, "r", encoding="utf-8") as f:
                    self.labels = [line.strip() for line in f if line.strip()]

            # 输出模型信息用于调试
            print(f"ML模型已加载: {model_path}")
            if self.labels:
                print(f"  模型标签: {self.labels}")
            print(f"  模型类别数: {len(self.model.classes_)}")

        except Exception as e:
            print(f"ML模型加载失败: {e}")
            self.model = None

    @property
    def available(self):
        """检查模型是否可用。

        Returns:
            bool: 如果模型已加载返回True，否则返回False
        """
        return self.model is not None

    def classify(self, landmarks):
        """对手部关键点进行分类，返回手势名称。

        这是简化的分类接口，只返回手势名称，不返回置信度。
        如果置信度不足，返回None。

        Args:
            landmarks: MediaPipe输出的21个手部关键点

        Returns:
            str或None: 手势名称（如"index_right"），置信度不足时返回None
        """
        result, _ = self.classify_with_confidence(landmarks)
        return result

    def classify_with_confidence(self, landmarks):
        """对手部关键点进行分类，返回手势名称和置信度。

        分类流程：
        1. 调用 normalize_landmarks 进行归一化（flip_x=True确保镜像坐标系一致）
        2. 使用SVM模型的 predict_proba 获取各类别的概率
        3. 取概率最高的类别作为预测结果
        4. 如果最高概率低于阈值，返回None避免误识别

        Args:
            landmarks: MediaPipe输出的21个手部关键点

        Returns:
            tuple: (gesture_name, confidence)
                - gesture_name: 手势名称（如"index_right"），置信度不足时返回None
                - confidence: 置信度（0-1之间的浮点数）

        注意：
            flip_x=True 必须与数据采集时保持一致，否则会导致左右方向识别反。
            当前设置：采集时flip_x=True，预测时flip_x=True。
        """
        # 检查模型是否可用
        if not self.available or not landmarks:
            return None, 0.0

        # 归一化关键点，flip_x=True确保与采集时坐标系一致
        # reshape(1, -1)将一维数组转换为二维（1个样本，42个特征）
        features = normalize_landmarks(landmarks, flip_x=True).reshape(1, -1)

        # 使用SVM模型预测各类别的概率
        # predict_proba返回形状为(1, n_classes)的数组，取第一个样本的结果
        proba = self.model.predict_proba(features)[0]
        max_proba = np.max(proba)

        # 如果最高概率低于阈值，返回None避免误识别
        if max_proba < self.confidence_threshold:
            return None, max_proba

        # 取概率最高的类别索引
        pred_idx = np.argmax(proba)

        # 将索引转换为手势名称
        if self.labels and 0 <= pred_idx < len(self.labels):
            return self.labels[pred_idx], max_proba
        return str(pred_idx), max_proba
