import matplotlib.pyplot as plt
import numpy as np
import torch  # 注意：当前代码中未实际使用torch，可移除
import cv2
import os

# ★ 修复：所有相对路径改为相对脚本所在目录解析。
#   原代码用 './Car.jpg'、'./singledigit/' 这类相对当前工作目录的路径，
#   只从 src/ 目录内运行才能找到文件；从仓库根目录执行 python src/getplate.py 会直接崩。
#   这里只改路径的解析基准，不涉及任何算法逻辑。
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 整合后数据统一放在仓库根的 data/ 下，这里指向它
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), 'data')


# ★ 修复：OpenCV 的 imread/imwrite 在 Windows 上不支持含中文的路径。
#   本仓库路径本身就带中文（车牌识别CarPlateRecognizition-streamlit），一旦传入绝对路径，
#   imread 会静默返回 None、imwrite 会静默不写文件（不抛异常，最难排查）。
#   下面两个函数用 numpy 读写字节 + imdecode/imencode 绕过，行为与原 API 一致。
def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """等价于 cv2.imread，但支持中文路径；读取失败返回 None。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite_unicode(path, img):
    """等价于 cv2.imwrite，但支持中文路径；返回是否写入成功。"""
    ext = os.path.splitext(path)[1] or '.jpg'
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(path)
    return True


def find_card(I):
    """
    基于蓝色像素统计定位车牌区域

    原理：中国普通车牌为蓝底白字，通过统计每行/每列的蓝色像素数量，
         找到蓝色像素最密集的区域作为车牌候选区。

    Args:
        I: BGR格式的原始图像 (numpy array)

    Returns:
        裁剪后的车牌区域图像

    注意：该方法仅适用于蓝牌，且对光照、角度敏感；
         嵌套循环效率较低，生产环境建议改用向量化操作或HSV色彩空间。
    """
    [y, x, z] = I.shape  # y=高, x=宽, z=通道数(BGR)

    # ========== 1. 垂直方向（Y轴）定位 ==========
    Blue_y = np.zeros((y, 1))  # 每行蓝色像素计数
    for i in range(y):
        for j in range(x):
            # 蓝色判定条件（BGR格式）：
            # B通道(I[:,:,0]) >= 119 → 蓝色分量足够强
            # R通道(I[:,:,2]) <= 30  → 红色分量足够弱
            if (I[i, j, 2] <= 30) and (I[i, j, 0] >= 119):
                Blue_y[i][0] += 1

    # 找到蓝色像素最多的行作为基准点
    MaxY = np.argmax(Blue_y)

    # 从基准点向上搜索，直到连续行蓝色像素 < 5，确定上边界PY1
    PY1 = MaxY
    while (Blue_y[PY1, 0] >= 5) and (PY1 > 0):
        PY1 -= 1

    # 从基准点向下搜索，确定下边界PY2
    PY2 = MaxY
    while (Blue_y[PY2, 0] >= 5) and (PY2 < y - 1):
        PY2 += 1

    # ========== 2. 水平方向（X轴）定位 ==========
    Blue_x = np.zeros((1, x))  # 每列蓝色像素计数
    for i in range(x):
        for j in range(PY1, PY2):  # 仅在已确定的Y范围内搜索
            if (I[j, i, 2] <= 30) and (I[j, i, 0] >= 119):
                Blue_x[0][i] += 1

    # 从左向右找第一个蓝色像素 >= 3 的列作为左边界
    PX1 = 0
    while (Blue_x[0, PX1] < 3) and (PX1 < x - 1):
        PX1 += 1

    # 从右向左找右边界
    PX2 = x - 1
    while (Blue_x[0, PX2] < 3) and (PX2 > PX1):
        PX2 -= 1

    # ========== 3. 边界修正（向外扩展防止截断字符） ==========
    PX1 -= 2
    PX2 += 2

    # 在 find_card 函数返回前添加 Y 轴安全内缩
    # 原代码：return I[PY1:PY2, max(0, PX1 - 2): min(x, PX2), :]

    # 修改为：上下各内缩 5~8 像素（根据实际图像分辨率调整）
    safe_margin_y = 6
    safe_PY1 = min(PY1 + safe_margin_y, PY2 - 1)
    safe_PY2 = max(PY2 - safe_margin_y, PY1 + 1)

    return I[safe_PY1:safe_PY2, max(0, PX1 - 2): min(x, PX2), :]


def divide(I):
    """
    统计车牌图像每列的白色像素数量（垂直投影）

    用途：用于分析字符间距，白色像素少的列对应字符间隙

    Args:
        I: 车牌区域BGR图像

    Returns:
        White_x: shape=(x,1) 的数组，每个元素为该列G通道>176的像素数
    """
    [y, x, z] = I.shape
    White_x = np.zeros((x, 1))
    for i in range(x):
        for j in range(y):
            # 使用G通道判断白色（白字在BGR三通道值都较高）
            if I[j, i, 1] > 176:
                White_x[i][0] += 1
    return White_x


def divide_each_character(I):
    """
    基于垂直投影的字符分割

    原理：遍历每列白色像素数，连续高于阈值(8)的列属于同一字符，
         当连续宽度超过经验阈值(20*t)后遇到低值列，则认为一个字符结束。

    Args:
        I: 车牌区域BGR图像

    Returns:
        res: 列表，每个元素为 [start_col, end_col] 表示一个字符的列范围
    """
    [y, x, z] = I.shape

    # ★ 新增：计算水平投影（每行的白色像素数）
    White_y = np.zeros(y)
    for i in range(y):
        for j in range(x):
            if I[i, j, 1] > 176:
                White_y[i] += 1
    # 找出包含字符主体的有效行范围（剔除上下边缘的铆钉行）
    row_thresh = np.max(White_y) * 0.3
    valid_rows = np.where(White_y >= row_thresh)[0]
    if len(valid_rows) == 0:
        return []
    y_start, y_end = valid_rows[0], valid_rows[-1]
    # ★ 仅在有效行范围内计算垂直投影（彻底消除铆钉对列投影的干扰）
    White_x = np.zeros((x, 1))
    for i in range(x):
        for j in range(y_start, y_end + 1):  # 仅遍历有效行
            if I[j, i, 1] > 176:
                White_x[i][0] += 1

    res = []
    length = 0  # 当前连续高像素列的累计宽度

    for i in range(White_x.shape[0]):
        # 经验缩放因子：根据车牌实际宽度与标准宽度(297px)的比例自适应
        t = I.shape[1] / 297
        num = White_x[i]

        if num > 8:
            # 当前列白色像素充足，属于字符区域
            length += 1
        elif length > 20 * t:
            # 当前列白色像素不足，且前一段连续宽度足够 → 一个字符结束
            # i-length-2 和 i+2 为经验边距补偿
            res.append([i - length - 2, i + 2])
            length = 0
        else:
            # 连续宽度不够（可能是噪声或间隙），重置
            length = 0

    return res


if __name__ == '__main__':
    # ========== 1. 读取并定位车牌 ==========
    img_path = os.path.join(DATA_DIR, 'demo', 'Car.jpg')
    I = imread_unicode(img_path)
    # ★ 修复：imread 读取失败时返回 None，原代码会往下走到 find_card 报
    #   "AttributeError: 'NoneType' object has no attribute 'shape'"，看不出真实原因。
    #   这里提前给出明确提示。
    if I is None:
        raise FileNotFoundError(
            f"无法读取图片 {img_path}，请确认文件存在且为有效图像格式")
    Plate = find_card(I)

    plt.imshow(Plate)  # 注意：matplotlib显示BGR会偏色，可用cv2.cvtColor转RGB
    plt.show()

    # ========== 2. 字符分割 ==========
    res = divide_each_character(Plate)
    # ★ 修复：路径改为基于脚本目录，并保留末尾分隔符，
    #   这样下面 plate_save_path + str(t) 的拼接方式可以原样不动。
    plate_save_path = os.path.join(BASE_DIR, 'singledigit') + os.sep

    # ========== 3. 逐字符处理并保存 ==========
    for t in range(len(res)):
        temp = res[t]
        char_roi = Plate[:, temp[0]:temp[1], :]

        # ★ 宽高比过滤：剔除过窄（铆钉/噪点）或过宽（粘连）的区域
        char_w = temp[1] - temp[0]
        char_h = char_roi.shape[0]
        aspect_ratio = char_w / char_h if char_h > 0 else 0

        # 标准车牌字符宽高比约在 0.4 ~ 0.9 之间
        if not (0.3 <= aspect_ratio <= 1.0):
            print(f"跳过异常区域 {t}: 宽高比={aspect_ratio:.2f}")
            continue

        # ★ 面积过滤：铆钉像素数远少于正常字符
        gray_char = cv2.cvtColor(char_roi, cv2.COLOR_BGR2GRAY)
        white_pixel_count = np.sum(gray_char > 125)
        if white_pixel_count < (char_h * char_w * 0.05):  # 有效白像素占比低于5%
            print(f"跳过异常区域 {t}: 有效像素过少")
            continue

        # ... 通过校验后再执行原有的居中、缩放、保存逻辑 ...
        # ★ 修复：subplot 索引上限是 7，分割出 7 个以上候选区时 subplot(1,7,8) 会抛
        #   ValueError 直接中断整个脚本。前 7 个照常显示，多余的只保存不绘图。
        if t < 7:
            plt.subplot(1, 7, t + 1)
        temp = res[t]

        # 裁剪单个字符并转灰度
        save_img = cv2.cvtColor(Plate[:, temp[0]:temp[1], :], cv2.COLOR_BGR2GRAY)

        # --- 将字符居中放置到正方形画布中 ---
        ma = max(save_img.shape[0], save_img.shape[1])  # 较长边
        mi = min(save_img.shape[0], save_img.shape[1])  # 较短边
        ans = np.zeros(shape=(ma, ma, 3), dtype=np.uint8)
        start = int(ma / 2 - mi / 2)  # 短边方向的居中偏移量

        # 二值化 + 居中填充（阈值125）
        # ★ 修复：原循环用 i 遍历 mi、j 遍历 ma，但 save_img[j, i] 的下标顺序是
        #   (行, 列)。当字符比高还宽（mi 等于宽度）时 j 会越界抛出 IndexError。
        #   这里给两个方向都加上 shape 守卫，正常的高瘦字符结果完全不变。
        n_row = min(ma, save_img.shape[0])
        n_col = min(mi, save_img.shape[1])
        for i in range(n_col):
            for j in range(n_row):
                if save_img[j, i] > 125:
                    for k in range(3):
                        ans[j, start + i, k] = 255

        # ！！！原：合并通道并统一缩放到25x25（适配后续CNN输入尺寸）
        ans = cv2.merge([ans[:, :, 0], ans[:, :, 1], ans[:, :, 2]])
        ans = cv2.resize(ans, (25, 25))

        # 创建子目录并保存
        dir_name = plate_save_path + str(t)
        # ★ 修复：原 os.mkdir 在目录已存在时抛 FileExistsError，
        #   导致脚本只能成功运行一次，第二次必崩。改为 exist_ok=True，重复运行会覆盖旧图。
        os.makedirs(dir_name, exist_ok=True)
        if not imwrite_unicode(dir_name + '/' + str(t) + '.jpg', ans):
            print(f"写入失败: {dir_name}")

        if t < 7:
            plt.imshow(ans)

    plt.show()