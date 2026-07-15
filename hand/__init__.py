"""
hand — 手势识别模块

本模块实现手势识别系统的核心功能，包括：
- 手部关键点检测（MediaPipe HandLandmarker）
- 手势分类（SVM分类器）
- 状态机（手势转动作）
- 数据管理（用户配置、数据采集、模型训练）

子模块：
- code.py: GestureController门面类，整合检测和状态机
- gesture_detector.py: 手部检测和手势分类
- gesture_ml.py: SVM手势分类器
- gesture_sm.py: 手势状态机
- data_manager.py: 用户数据管理
- utils.py: 共享工具函数

使用示例：
    from hand.code import GestureController

    controller = GestureController(ml_model_path="path/to/model.pkl")
    controller.process_frame(frame)

    if controller.latest_gesture:
        print(f"动作: {controller.latest_gesture}")
"""
