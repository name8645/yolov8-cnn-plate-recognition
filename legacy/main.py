# ==================== 1. 导入依赖库 ====================
from torch.utils.data import DataLoader, SubsetRandomSampler  # 数据加载器与子集随机采样器
from torchvision.datasets import ImageFolder                  # 按文件夹结构自动读取图像并生成标签
from torchvision import transforms                            # 图像预处理/增强工具链
from torch import nn, optim                                   # 神经网络模块与优化器
import numpy as np                                            # 数值计算库
import torch                                                  # PyTorch 核心库
import time                                                   # 计时工具，用于统计训练耗时
import sys                                                    # 系统路径操作
import os                                                     # 文件与目录操作

# ==================== 2. 车牌字符标签映射表 ====================
# 将模型输出的数字索引(0-64)映射回对应的车牌字符
# ⚠️ 关键：此表的索引顺序必须与训练时 ImageFolder 对 characterData/data
#    文件夹的排序完全一致（数字0-9 → 字母A-Z，无I/O → 各省份拼音文件夹），
#    否则会出现“索引错位→识别成完全不同的字”。
#    省份拼音文件夹的中文含义：cuan=川, e1=鄂, gan=赣, gan1=甘, gui=贵,
#    gui1=桂, hei=黑, hu=沪, ji=冀, jin=津, jing=京, jl=吉, liao=辽, lu=鲁,
#    meng=蒙, min=闽, ning=宁, qing=青, qiong=琼, shan=陕, su=苏, sx=晋,
#    wan=皖, xiang=湘, xin=新, yu=豫, yu1=渝, yue=粤, yun=云, zang=藏, zhe=浙
match = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: 'A', 11: 'B', 12: 'C', 13: 'D', 14: 'E', 15: 'F', 16: 'G', 17: 'H', 18: 'J',
    19: 'K', 20: 'L', 21: 'M', 22: 'N', 23: 'P', 24: 'Q', 25: 'R', 26: 'S', 27: 'T',
    28: 'U', 29: 'V', 30: 'W', 31: 'X', 32: 'Y', 33: 'Z',
    34: '川', 35: '鄂', 36: '赣', 37: '甘', 38: '贵', 39: '桂',
    40: '黑', 41: '沪', 42: '冀', 43: '津', 44: '京', 45: '吉', 46: '辽', 47: '鲁', 48: '蒙', 49: '闽',
    50: '宁', 51: '青', 52: '琼', 53: '陕', 54: '苏', 55: '晋', 56: '皖', 57: '湘', 58: '新', 59: '豫',
    60: '渝', 61: '粤', 62: '云', 63: '藏', 64: '浙'
}

# ==================== 3. 数据集加载与预处理 ====================
# ★ 修复：路径改为相对脚本所在目录解析。原代码用 './characterData/data' 这类相对当前工作目录
#   的路径，从仓库根目录运行 python src/main.py 会直接报 FileNotFoundError。
#   同时保证与 getplate.py 写入的 singledigit 目录严格一致。
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 整合后数据统一放在仓库根的 data/ 下
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), 'data')
data_path = os.path.join(DATA_DIR, 'character')  # 训练数据集根目录（需按类别分子文件夹存放）

# 定义图像预处理流水线
data_transform = transforms.Compose([
    transforms.Grayscale(),      # 转为单通道灰度图（车牌字符识别无需颜色信息，减少计算量）
    transforms.ToTensor()        # 转为张量并自动归一化到 [0, 1]，形状变为 (1, H, W)
])

# 使用 ImageFolder 自动按子文件夹名称生成标签（文件夹名即类别）
dataset = ImageFolder(data_path, transform=data_transform)

# ==================== 4. 划分训练集与验证集 ====================
validation_split = 0.1     # 验证集占比 10%
shuffle_dataset = True     # 是否打乱数据顺序，避免数据排列偏差
random_seed = 42           # 随机种子，保证每次划分结果可复现
batch_size = 256           # 统一在此处定义批次大小，避免多处覆盖造成混淆

dataset_size = len(dataset)           # 获取数据集总样本数
indices = list(range(dataset_size))   # 生成索引列表 [0, 1, 2, ..., N-1]
split = int(np.floor(validation_split * dataset_size))  # 计算验证集样本数量

# 打乱索引以实现随机划分
if shuffle_dataset:
    np.random.seed(random_seed)
    np.random.shuffle(indices)

# 前 split 个作为验证集，剩余作为训练集
train_indices, val_indices = indices[split:], indices[:split]

# 创建子集采样器，避免物理复制数据，仅通过索引访问对应子集
train_sampler = SubsetRandomSampler(train_indices)
test_sampler = SubsetRandomSampler(val_indices)

# 构建数据加载器（sampler 与 shuffle 不能同时使用，否则报错）
train_iter = DataLoader(dataset, batch_size=batch_size, sampler=train_sampler)
test_iter = DataLoader(dataset, batch_size=batch_size, sampler=test_sampler)

# ==================== 5. 设备配置 ====================
sys.path.append("..")  # 将上级目录加入模块搜索路径（用于导入自定义包）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 优先使用 GPU


# ==================== 6. ModernCharNet 模型定义 ====================
class ModernCharNet(nn.Module):
    """
    现代轻量级车牌字符识别网络（替代经典LeNet-5）
    输入: (batch, 1, 20, 20)
    输出: (batch, 65)
    改进点: ReLU+BN加速收敛、Dropout防过拟合、3层卷积提取更丰富特征
    """
    def __init__(self, num_classes=65):
        super(ModernCharNet, self).__init__()
        self.features = nn.Sequential(
            # Block 1: (1,20,20) → Conv3x3 → (32,18,18) → MaxPool → (32,9,9)
            # 公式: (20-3+1)=18, 18//2=9
            nn.Conv2d(1, 32, kernel_size=3, padding=0),
            nn.BatchNorm2d(32),       # 批归一化：加速收敛、稳定训练
            nn.ReLU(inplace=True),    # ReLU激活：解决Sigmoid梯度消失问题
            nn.MaxPool2d(2, 2),       # 2×2最大池化，下采样减半

            # Block 2: (32,9,9) → Conv3x3 → (64,7,7) → MaxPool → (64,3,3)
            # 公式: (9-3+1)=7, 7//2=3
            nn.Conv2d(32, 64, kernel_size=3, padding=0),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: (64,3,3) → Conv3x3 → (128,1,1)
            # 公式: (3-3+1)=1，恰好将空间维度压缩为1×1，无需额外全局池化
            nn.Conv2d(64, 128, kernel_size=3, padding=0),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),          # 随机丢弃50%神经元，防止小数据集过拟合
            nn.Linear(128, num_classes)  # 128维特征 → 65类分类
        )

    def forward(self, x):
        x = self.features(x)          # 特征提取: (batch, 128, 1, 1)
        x = x.view(x.size(0), -1)     # 展平: (batch, 128)
        x = self.classifier(x)        # 分类: (batch, 65)
        return x


# ==================== 7. 评估准确率函数 ====================
def evaluate_accuracy(data_iter, net, device=None):
    """在给定数据集上计算模型分类准确率"""
    if device is None and isinstance(net, torch.nn.Module):
        device = list(net.parameters())[0].device  # 自动获取模型所在设备

    acc_sum, n = 0.0, 0
    with torch.no_grad():  # 评估时不计算梯度，节省显存和计算开销
        for X, y in data_iter:
            if isinstance(net, torch.nn.Module):
                net.eval()  # 切换到评估模式（关闭Dropout/BN的训练行为）
                acc_sum += (net(X.to(device)).argmax(dim=1) == y.to(device)).float().sum().cpu().item()
                net.train()  # 评估完立即切回训练模式，避免影响后续训练
            else:
                # 兼容非 nn.Module 的自定义模型（d2l 早期版本遗留逻辑）
                if 'is_training' in net.__code__.co_varnames:
                    acc_sum += (net(X, is_training=False).argmax(dim=1) == y).float().sum().item()
                else:
                    acc_sum += (net(X).argmax(dim=1) == y).float().sum().item()
            n += y.shape[0]
    return acc_sum / n


# ==================== 8. 预测函数（批量推理）====================
def predict(img_loader, net, device=None):
    """对数据加载器中的图像进行批量预测，返回拼接后的车牌字符串"""
    if device is None and isinstance(net, torch.nn.Module):
        device = list(net.parameters())[0].device

    res = ''
    with torch.no_grad():
        for X, y in img_loader:  # 遍历预测数据集
            if isinstance(net, torch.nn.Module):
                net.eval()
                temp = net(X.to(device)).argmax(dim=1)  # 取每个样本预测概率最大的类别索引
                temp = temp.cpu().detach().tolist()     # 转移到CPU并转为Python列表
                for i in temp:
                    res += str(match[i])  # 将索引映射为字符并拼接
                net.train()  # 切回训练模式
    return res


# ==================== 9. 训练函数 ====================
def train_ch5(net, train_iter, test_iter, optimizer, device, num_epochs):
    """完整的训练循环，每轮打印 loss、训练准确率、测试准确率和耗时"""
    net = net.to(device)
    print("training on ", device)
    loss_fn = torch.nn.CrossEntropyLoss()  # 交叉熵损失（适用于多分类任务）

    for epoch in range(num_epochs):
        train_l_sum, train_acc_sum, n, batch_count, start = 0.0, 0.0, 0, 0, time.time()
        for X, y in train_iter:
            X = X.to(device)
            y = y.to(device)

            y_hat = net(X)          # 前向传播
            l = loss_fn(y_hat, y)   # 计算损失
            optimizer.zero_grad()   # 清零梯度（PyTorch默认累积梯度）
            l.backward()            # 反向传播计算梯度
            optimizer.step()        # 更新模型参数

            train_l_sum += l.cpu().item()
            train_acc_sum += (y_hat.argmax(dim=1) == y).sum().cpu().item()
            n += y.shape[0]
            batch_count += 1

        test_acc = evaluate_accuracy(test_iter, net)
        print('epoch %d, loss %.4f, train acc %.3f, test acc %.3f, time %.1f sec'
              % (epoch + 1, train_l_sum / batch_count, train_acc_sum / n, test_acc, time.time() - start))


# ==================== 10. 模型实例化与训练/加载 ====================
net = ModernCharNet(num_classes=65)
print(net)  # 打印网络结构，确认维度正确

lr, num_epochs = 0.001, 10
# Adam优化器 + L2正则化(weight_decay)，双重防过拟合
optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)

checkpoint_save_path = os.path.join(BASE_DIR, "ModernCharNet.pth")
if os.path.exists(checkpoint_save_path):
    # 如果权重文件已存在，直接加载跳过训练
    print('load the model')
    # map_location=device 确保GPU训练的模型可在CPU上正常加载
    net.load_state_dict(torch.load(checkpoint_save_path, map_location=device))
else:
    # 否则执行完整训练并保存权重
    train_ch5(net, train_iter, test_iter, optimizer, device, num_epochs)
    torch.save(net.state_dict(), checkpoint_save_path)

# ==================== 11. 车牌字符识别推理 ====================
pre_path = os.path.join(BASE_DIR, 'singledigit')  # 待识别的单字符图片目录（需按ImageFolder格式组织）
pre_transform = transforms.Compose([
    transforms.Grayscale(),              # 转灰度，与训练时一致
    # ⚠️ 必须用 Resize 而不是 CenterCrop：切分出的单字是 25×25，
    #    若用 CenterCrop(20,20) 会裁掉高瘦字符(如E)的上下横，导致误识别。
    #    训练图是正好 20×20，Resize 整体缩放才能与训练风格对齐。
    transforms.Resize(size=(20, 20)),
    transforms.ToTensor()               # 转张量并归一化
])

# ★ 修复：singledigit 为空时 ImageFolder 会抛 "FileNotFoundError: Couldn't find any class folder"，
#   提示看不出该做什么。这里明确告知先跑 getplate.py。
if not os.path.isdir(pre_path) or not any(
        os.path.isdir(os.path.join(pre_path, d)) for d in os.listdir(pre_path)):
    raise FileNotFoundError(
        f"{pre_path} 下没有任何字符子目录，请先运行 getplate.py 生成单字符图片")

preset = ImageFolder(pre_path, transform=pre_transform)
pre_iter = DataLoader(preset)         # 默认 batch_size=1，按文件夹顺序加载
ans = predict(pre_iter, net)          # 批量预测并拼接结果
print('预测结果为：' + ans)