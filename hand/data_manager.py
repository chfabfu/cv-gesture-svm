"""
data_manager.py — 用户数据管理模块

本模块负责管理用户手势数据的采集、存储、训练和加载。
是手势识别系统的数据层组件，为SVM分类器提供训练数据和模型。

数据目录结构:
  hand/profiles/{用户名}/
    ├── keypoint.csv           # 采集的特征数据（每行: 标签索引, 42个归一化坐标）
    ├── gesture_labels.csv     # 标签名称列表（每行一个手势名称）
    └── gesture_classifier.pkl # 训练好的 SVM 模型（joblib格式）

  hand/config.json             # 记录上次使用的用户 {"active_profile": "xxx"}

主要功能:
  - 用户配置文件管理（创建、删除、列出）
  - 手势数据采集（逐条追加到CSV文件）
  - SVM模型训练（使用sklearn的SVC）
  - 模型加载和激活

采集流程: create_profile → save_sample（逐条追加）→ train_model
加载流程: load_active_profile → get_model_path → 传给 GestureController

依赖关系:
  - numpy: 用于数据处理
  - sklearn: 用于SVM模型训练
  - joblib: 用于模型序列化

使用示例:
    # 创建用户并采集数据
    create_profile("test_user")
    save_sample("test_user", 0, features)  # 0 = fist

    # 训练模型
    success, message = train_model("test_user")

    # 加载用户模型
    save_active_profile("test_user")
    model_path = get_model_path("test_user")
"""
import os
import json
import shutil
import numpy as np

# 用户配置文件目录
PROFILES_DIR = os.path.join(os.path.dirname(__file__), "profiles")

# 配置文件路径，记录当前激活的用户
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

# 手势标签列表（索引即为 CSV 中存储的标签编号）
# 每个手势对应一个数字键（0-7），用于数据采集时的标记
GESTURE_LABELS = [
    "fist",        # 0: 握拳
    "palm_open",   # 1: 张开手掌
    "v_sign",      # 2: V手势（食指和中指张开）
    "index_up",    # 3: 食指向上
    "index_right", # 4: 食指向右
    "index_left",  # 5: 食指向左
    "thumb_down",  # 6: 拇指向下
    "pinky",       # 7: 小拇指
]

# 键盘按键 → 手势名称（采集数据时用，Windows keycode = ASCII）
# 用户按数字键0-7来标记当前手势
GESTURE_KEY_MAP = {
    ord('0'): "fist",
    ord('1'): "palm_open",
    ord('2'): "v_sign",
    ord('3'): "index_up",
    ord('4'): "index_right",
    ord('5'): "index_left",
    ord('6'): "thumb_down",
    ord('7'): "pinky",
}

# 反向映射: 手势名称 → 标签索引（O(1) 查找，避免 .index() 遍历）
# 用于将手势名称快速转换为CSV中存储的标签编号
GESTURE_NAME_TO_IDX = {name: i for i, name in enumerate(GESTURE_LABELS)}


def _ensure_dir(path):
    """确保目录存在，如果不存在则创建。

    Args:
        path: 目录路径
    """
    os.makedirs(path, exist_ok=True)


def get_profile_dir(name):
    """获取用户配置文件目录路径。

    Args:
        name: 用户名

    Returns:
        str: 用户配置文件目录路径
    """
    return os.path.join(PROFILES_DIR, name)


def list_profiles():
    """列出所有已训练模型的用户。

    只返回已训练过SVM模型的用户，用于"加载用户"功能。

    Returns:
        list: 用户名列表（已排序）
    """
    if not os.path.exists(PROFILES_DIR):
        return []
    profiles = []
    for d in os.listdir(PROFILES_DIR):
        model_path = os.path.join(PROFILES_DIR, d, "gesture_classifier.pkl")
        if os.path.isfile(model_path):
            profiles.append(d)
    return sorted(profiles)


def list_all_profiles():
    """列出所有用户（包括未训练模型的用户）。

    返回所有用户目录，用于"删除用户"和"追加录入"功能。

    Returns:
        list: 用户名列表（已排序）
    """
    if not os.path.exists(PROFILES_DIR):
        return []
    return sorted(d for d in os.listdir(PROFILES_DIR)
                   if os.path.isdir(os.path.join(PROFILES_DIR, d)))


def delete_profile(name):
    """删除用户配置文件目录（包括所有数据和模型）。

    Args:
        name: 用户名

    注意：此操作不可逆，会删除用户的所有数据。
    """
    d = get_profile_dir(name)
    if os.path.exists(d):
        shutil.rmtree(d)


def get_model_path(name):
    """获取用户SVM模型文件路径。

    Args:
        name: 用户名

    Returns:
        str: 模型文件路径（.pkl文件）
    """
    return os.path.join(get_profile_dir(name), "gesture_classifier.pkl")


def get_csv_path(name):
    """获取用户数据CSV文件路径。

    Args:
        name: 用户名

    Returns:
        str: CSV文件路径
    """
    return os.path.join(get_profile_dir(name), "keypoint.csv")


def get_labels_path(name):
    """获取用户标签文件路径。

    Args:
        name: 用户名

    Returns:
        str: 标签文件路径（.csv文件，每行一个手势名称）
    """
    return os.path.join(get_profile_dir(name), "gesture_labels.csv")


def create_profile(name):
    """创建用户配置文件目录和标签文件。

    创建流程：
    1. 创建用户目录
    2. 创建标签文件（gesture_labels.csv）
    3. 如果标签文件已存在，不覆盖

    Args:
        name: 用户名

    Returns:
        str: 用户目录路径
    """
    d = get_profile_dir(name)
    _ensure_dir(d)

    # 创建标签文件（如果不存在）
    labels_path = get_labels_path(name)
    if not os.path.exists(labels_path):
        with open(labels_path, "w", encoding="utf-8") as f:
            for label in GESTURE_LABELS:
                f.write(label + "\n")

    return d


def save_sample(name, label_idx, features, fh=None):
    """保存一个手势样本到CSV文件。

    数据格式：标签索引,特征1,特征2,...,特征42
    例如：0,0.123,0.456,...,0.789

    Args:
        name: 用户名
        label_idx: 手势标签索引（0-7，对应GESTURE_LABELS）
        features: 归一化后的特征向量（42个浮点数）
        fh: 文件句柄（可选）
            - 如果提供，写入该句柄（调用者负责打开/关闭）
            - 如果为None，自动打开/关闭文件
            使用文件句柄可以避免每帧都打开/关闭文件，提高性能
    """
    if fh is not None:
        # 使用提供的文件句柄
        fh.write(f"{label_idx}" + "".join(f",{v}" for v in features) + "\n")
    else:
        # 自动打开/关闭文件
        csv_path = get_csv_path(name)
        with open(csv_path, "a", newline="") as f:
            f.write(f"{label_idx}" + "".join(f",{v}" for v in features) + "\n")


def load_data(name):
    """加载用户的训练数据。

    从CSV文件加载特征数据和标签，用于模型训练。

    Args:
        name: 用户名

    Returns:
        tuple: (X, y, labels)
            - X: 特征矩阵，形状为(n_samples, 42)
            - y: 标签数组，形状为(n_samples,)
            - labels: 标签名称列表
            如果数据不存在或为空，返回(None, None, None)
    """
    csv_path = get_csv_path(name)
    labels_path = get_labels_path(name)

    # 检查CSV文件是否存在
    if not os.path.exists(csv_path):
        return None, None, None

    # 加载标签名称
    labels = GESTURE_LABELS[:]  # 使用默认标签
    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f if line.strip()]

    # 加载CSV数据
    data = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)

    # 处理空数据
    if data.size == 0:
        return None, None, labels

    # 处理单样本情况（1D数组）
    if data.ndim == 1:
        data = data.reshape(1, -1)

    # 分离特征和标签
    # 第一列是标签索引，后面42列是特征
    y = data[:, 0].astype(int)
    X = data[:, 1:]

    return X, y, labels


def train_model(name):
    """训练SVM模型并保存。

    训练流程：
    1. 加载CSV训练数据
    2. 检查样本数量（至少需要10条）
    3. 创建SVM Pipeline（StandardScaler + SVC）
    4. 进行交叉验证评估（如果样本足够）
    5. 训练最终模型
    6. 保存模型到pkl文件

    Args:
        name: 用户名

    Returns:
        tuple: (success, message)
            - success: 是否训练成功
            - message: 训练结果消息（包含准确率等信息）

    SVM参数说明：
        - kernel='rbf': 径向基核函数，适合非线性分类
        - C=10: 正则化参数，越大越严格
        - gamma='scale': 核函数系数，自动缩放
        - probability=True: 启用概率估计，用于置信度计算
        - random_state=42: 随机种子，确保结果可复现
    """
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    import joblib

    # 加载训练数据
    X, y, labels = load_data(name)

    # 检查样本数量
    if X is None or len(X) < 10:
        return False, f"样本太少 ({len(X) if X is not None else 0}条)，至少需要10条"

    # 输出训练数据统计信息
    print(f"  训练数据: {len(X)}条样本, {len(set(y))}个类别")
    unique, counts = np.unique(y, return_counts=True)
    for idx, cnt in zip(unique, counts):
        label_name = labels[int(idx)] if int(idx) < len(labels) else f"class_{idx}"
        print(f"    {label_name}: {cnt}条")

    # 创建SVM Pipeline
    # StandardScaler: 标准化特征（均值为0，方差为1）
    # SVC: 支持向量分类器
    clf = make_pipeline(
        StandardScaler(),
        SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
    )

    # 交叉验证评估（如果样本足够）
    cv_acc = "N/A"
    if len(set(y)) >= 2 and len(X) >= 20:
        # 计算交叉验证折数（取最小值：5折或最小类别样本数）
        cv_folds = min(5, min(np.bincount(y)))
        if cv_folds >= 2:
            scores = cross_val_score(clf, X, y, cv=cv_folds)
            cv_acc = f"{scores.mean():.1%}"

    # 训练最终模型
    clf.fit(X, y)
    train_acc = clf.score(X, y)

    # 保存模型
    model_path = get_model_path(name)
    _ensure_dir(os.path.dirname(model_path))
    joblib.dump(clf, model_path)

    # 返回训练结果
    sample_count = len(X)
    class_count = len(set(y))
    return True, f"训练完成! 样本:{sample_count} 类别:{class_count} 准确率:{train_acc:.1%} 交叉验证:{cv_acc}"


def load_active_profile():
    """从配置文件加载当前激活的用户名。

    配置文件格式：{"active_profile": "用户名"}

    Returns:
        str或None: 当前激活的用户名，如果没有则返回None
    """
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                config = json.load(f)
            return config.get("active_profile")
        except Exception:
            pass
    return None


def save_active_profile(name):
    """保存当前激活的用户名到配置文件。

    Args:
        name: 用户名，如果为None则清除激活用户
    """
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump({"active_profile": name}, f, ensure_ascii=False)
