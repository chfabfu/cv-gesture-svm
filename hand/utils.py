"""
utils.py — 共享工具函数

本模块提供手势关键点归一化功能，被以下模块共用：
- gesture_detector.py: 手势检测时调用
- gesture_ml.py: ML分类器调用
- main_ui.py: 数据采集时调用

提取到此处避免循环导入。
"""
import numpy as np


def normalize_landmarks(landmarks, flip_x=False):
    """将21个手部关键点归一化，用于SVM分类器训练和预测。

    归一化流程：
    1. 以手腕（landmarks[0]）为原点，计算相对坐标
    2. 可选：翻转x坐标（用于镜像画面，确保采集和预测坐标系一致）
    3. 按最大距离缩放，使特征向量长度为1

    Args:
        landmarks: MediaPipe HandLandmarker输出的21个关键点
                   每个关键点有x, y, z三个坐标（归一化到0-1范围）
        flip_x: 是否翻转x坐标。
                - True: 用于数据采集（用户看到镜像画面）
                - False: 用于预测（默认值，与采集时保持一致）

    Returns:
        numpy.ndarray: 形状为(42,)的一维数组，格式为[x0,y0,x1,y1,...,x20,y20]
                       用于SVM分类器的输入特征

    注意：
        采集数据和预测时必须使用相同的flip_x值，否则会导致左右方向识别反。
        当前设置：采集时flip_x=True，预测时flip_x=True。
    """
    # 1. 提取手腕坐标作为原点
    wrist_x = landmarks[0].x
    wrist_y = landmarks[0].y

    # 2. 计算相对于手腕的坐标
    # 使用numpy数组提高性能，避免逐点计算
    xs = np.empty(21, dtype=np.float32)
    ys = np.empty(21, dtype=np.float32)
    for i, lm in enumerate(landmarks):
        xs[i] = lm.x - wrist_x
        ys[i] = lm.y - wrist_y

    # 3. 翻转x坐标（镜像画面处理）
    # 摄像头画面会被水平翻转显示（cv2.flip(frame, 1)），用户看到的是镜像画面
    # 但MediaPipe检测的是原始画面，所以需要翻转x坐标使坐标系与用户视角一致
    if flip_x:
        xs = -xs

    # 4. 交错合并为[x0,y0,x1,y1,...]格式
    # 这是SVM分类器期望的输入格式
    coords = np.empty(42, dtype=np.float32)
    coords[0::2] = xs  # 偶数索引存放x坐标
    coords[1::2] = ys  # 奇数索引存放y坐标

    # 5. 按最大距离归一化，使特征向量长度为1
    # 这样可以消除手部大小和距离摄像头远近的影响
    max_dist = np.sqrt(xs * xs + ys * ys).max()
    if max_dist < 1e-6:  # 防止除以0（所有点重合的情况）
        max_dist = 1.0

    coords /= max_dist
    return coords
