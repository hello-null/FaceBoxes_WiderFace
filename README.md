# FaceBoxes 人脸检测网络 PyTorch 实现

本项目是 FaceBoxes 人脸检测算法的 PyTorch 复现版本，在 WIDER FACE 数据集上进行了完整的训练，并开源了模型权重，方便二次使用。
项目主要是面向初学者，提供一个完整的实现并包含注释，方便学习。

---

# 推理结果展示

以下展示模型在 WIDER FACE 验证集（12--Group 类别）上的推理效果：

![推理结果 1](./infer_result_100/result_12_Group_Group_12_Group_Group_12_10.jpg)
![推理结果 2](./infer_result_100/result_12_Group_Group_12_Group_Group_12_29.jpg)
![推理结果 3](./infer_result_100/result_12_Group_Group_12_Group_Group_12_80.jpg)
![推理结果 4](./infer_result_100/result_12_Group_Group_12_Group_Group_12_101.jpg)
![推理结果 5](./infer_result_100/result_12_Group_Group_12_Group_Group_12_112.jpg)
![推理结果 6](./infer_result_100/result_12_Group_Group_12_Group_Group_12_123.jpg)
![推理结果 7](./infer_result_100/result_12_Group_Group_12_Group_Group_12_144.jpg)
![推理结果 8](./infer_result_100/result_12_Group_Group_12_Group_Group_12_249.jpg)
![推理结果 9](./infer_result_100/result_12_Group_Large_Group_12_Group_Large_Group_12_15.jpg)
![推理结果 10](./infer_result_100/result_12_Group_Team_Organized_Group_12_Group_Team_Organized_Group_12_778.jpg)
![推理结果 11](./infer_result_100/result_12_Group_Team_Organized_Group_12_Group_Team_Organized_Group_12_653.jpg)

更多请见项目目录下的 `infer_result_100/` 文件夹。

**推理参数**：
- 置信度阈值：0.55
- NMS 阈值：0.5
- 输入尺寸：1024 × 1024

**说明**：绿色框为检测到的人脸，框上数字为置信度分数。

**不足之处**: 模型仍然出现一些检测错误，如漏检人脸、错检人脸等。

---

## 项目简介

FaceBoxes 是一种轻量级的人脸检测网络，专为实时人脸检测任务设计。本项目完整实现了论文中的网络架构，包括：

- **多尺度特征图检测**：使用 32×32、16×16、8×8 三个尺度的特征图
- **Dense Anchor 策略**：对小目标使用密集锚框提升检测效果
- **Inception 模块**：采用多分支结构提取丰富特征
- **CRelu 激活**：使用 Concatenated ReLU 增强表达能力

---

## 项目结构

```
FaceBoxes_WiderFace_codex/
├── Config.py              # 参数配置文件
├── Model.py               # FaceBoxes 网络模型定义
├── FaceBoxesLoss.py       # 损失函数（分类损失 + 坐标回归损失）
├── Loader.py              # 数据加载器（WIDER FACE 数据集）
├── PriorBoxGenerator.py   # 先验框（Anchor）生成器
├── Run.py                 # 主程序入口（训练/推理）
├── README.md              # 项目说明文档
├── 2018 FaceBoxes.pdf     # 原始论文
├── 12--Group/             # 验证集图片（WIDER FACE val）
│   └── *.jpg              # 推理用原始图片
├── train_wf/              # 训练输出目录
│   ├── training_log.txt   # 训练日志
│   ├── ckpt_epoch_*.pth   # 各 epoch 权重
│   └── ckpt_final.pth     # 最终模型权重
└── infer_result_100/      # 推理结果输出目录
```

## 核心文件说明

| 文件 | 功能 |
|------|------|
| **Config.py** | 集中管理所有超参数：学习率、批大小、锚框配置、训练轮次等 |
| **Model.py** | 定义 FaceBoxes 网络结构，包含 CRelu、Inception、Multibox 等模块 |
| **FaceBoxesLoss.py** | 实现 SSD 风格的检测损失，包含 Hard Negative Mining 策略 |
| **Loader.py** | 数据加载与增强：Letterbox 缩放、水平翻转、归一化等 |
| **PriorBoxGenerator.py** | 生成多尺度先验框，支持 Dense Anchor 配置 |
| **Run.py** | 训练和推理的主入口，包含可视化功能 |

---

## 数据集

本项目使用 [WIDER FACE 飞桨](https://aistudio.baidu.com/datasetdetail/4336) 数据集进行训练和验证。

### 数据集结构：

```
WIDER_FACE/
├── wider_face_split/
│   ├── wider_face_train_bbx_gt.txt    # 训练集标注
│   └── wider_face_val_bbx_gt.txt      # 验证集标注
├── WIDER_train/
│   └── images/
│       ├── 0--Parade/
│       ├── 1--Handshaking/
│       └── ...
└── WIDER_val/
    └── images/
        ├── 0--Parade/
        └── ...
```

### 标注格式

详细请见`WIDER_FACE\wider_face_split\readme.txt`，其中`x1 y1`表示检测框左上角坐标。

每张图片的标注格式如下：
```
图片路径
人脸数量
x1 y1 w h blur expression illumination invalid occlusion pose
x1 y1 w h blur expression illumination invalid occlusion pose
...
```

### 数据集统计

| 数据集 | 图片数量 | 人脸框数量 |
|--------|----------|------------|
| 训练集 | 12,880 | 约 28 万 |
| 验证集 | 3,226 | 约 3.6 万 |

---

## 我的环境

### 硬件配置

| 组件 | 配置 |
|------|------|
| **GPU** | NVIDIA Tesla T4 16GB |
| **CPU** | 多核处理器 |
| **内存** | 16GB+ |
| **存储** | 50GB+（数据集 + 权重） |

### 软件依赖

请根据代码导入的库自行安装。

---

## 训练配置

### 核心参数

| 参数 | 值 | 说明 |
|------|-----|------|
| **输入尺寸** | 1024 × 1024 | 网络输入图像尺寸 |
| **批大小** | 128 | 每批次样本数 |
| **初始学习率** | 1e-3 | SGD 优化器初始 lr |
| **动量** | 0.9 | SGD 动量参数 |
| **权重衰减** | 5e-4 | L2 正则化系数 |
| **学习率衰减** | [40, 60, 80] | MultiStepLR 里程碑 |
| **衰减因子** | 0.1 | 学习率衰减倍数 |
| **总训练轮次** | 100 | 完整训练 epoch 数 |
| **正样本阈值** | 0.35 | IoU ≥ 0.35 视为正样本 |
| **负样本比例** | 3 | 负样本最多为正样本的 3 倍 |
| **坐标损失权重** | 2.0 | loc_loss 的权重系数 |
| **NMS 阈值** | 0.5 | 非极大值抑制阈值 |
| **置信度阈值** | 0.55 | 过滤低分检测框 |

### 锚框配置

| 特征图尺度 | 下采样步长 | 锚框尺寸 | Dense 密度 |
|-----------|-----------|---------|-----------|
| 32 × 32 | 32 | 32, 64, 128 | 4 (32), 2 (64), 1 (128) |
| 16 × 16 | 64 | 256 | 1 |
| 8 × 8 | 128 | 512 | 1 |

**总锚框数量**：21,824 个先验框

### 数据增强

- ✅ **Letterbox 缩放**：保持宽高比，灰色填充
- ✅ **水平翻转**：概率 0.5
- ✅ **归一化**：ImageNet 均值和标准差
  - Mean: (0.485, 0.456, 0.406)
  - Std: (0.229, 0.224, 0.225)

---

## 训练结果

### 训练统计

| 指标 | 数值 |
|------|------|
| **训练设备** | NVIDIA Tesla T4 16GB |
| **单 epoch 耗时** | ~3 分钟 |
| **总训练时间** | ~5 小时 |
| **最终损失** | 5.49 |
| **最终分类损失** | 1.91 |
| **最终坐标损失** | 1.79 |
| **平均正样本数** | ~7,417 / batch |
| **平均负样本数** | ~22,252 / batch |

### 损失曲线

训练过程中的损失变化：

| Epoch | 总损失 | 分类损失 | 坐标损失 | 学习率 |
|-------|--------|----------|----------|--------|
| 1 | 13.86 | 3.76 | 5.05 | 1e-3 |
| 10 | 7.80 | 2.27 | 2.77 | 1e-3 |
| 20 | 6.60 | 2.09 | 2.25 | 1e-3 |
| 30 | 6.13 | 2.01 | 2.06 | 1e-3 |
| 40 | 5.85 | 1.96 | 1.94 | 1e-3 |
| 50 | 5.59 | 1.92 | 1.83 | 1e-4 |
| 60 | 5.53 | 1.91 | 1.81 | 1e-4 |
| 70 | 5.50 | 1.91 | 1.79 | 1e-5 |
| 80 | 5.50 | 1.91 | 1.80 | 1e-5 |
| 90 | 5.49 | 1.91 | 1.79 | 1e-6 |
| 100 | 5.49 | 1.91 | 1.79 | 1e-6 |

### 权重文件

训练生成的权重文件保存在 `train_wf/` 目录：
Epoch从1开始。

```
train_wf/
├── ckpt_epoch_70.pth    # Epoch 70 权重
├── ckpt_epoch_75.pth    # Epoch 75 权重
├── ckpt_epoch_80.pth    # Epoch 80 权重
├── ckpt_epoch_85.pth    # Epoch 85 权重
├── ckpt_epoch_90.pth    # Epoch 90 权重
├── ckpt_epoch_95.pth    # Epoch 95 权重
├── ckpt_epoch_100.pth   # Epoch 100 权重
└── training_log.txt     # 完整训练日志
```

---

## 使用方法

### 1. 准备数据集

`Config.py`中参数有详细注释，根据需要修改。

下载 WIDER FACE 数据集并修改 `Config.py` 中的路径：

```python
# Config.py
train_label_path = r"你的路径/WIDER_FACE/wider_face_split/wider_face_train_bbx_gt.txt"
train_image_prefix = r"你的路径/WIDER_FACE/WIDER_train/images"
vis_folder = r"你的路径/WIDER_FACE/WIDER_val/images/12--Group"
```

### 2. 训练模型

```python
# Run.py
if __name__ == "__main__":
    cfg = get_default_config()
    run_train(cfg)  # 取消注释这行
    # run_inference(cfg)
```

运行训练：

```bash
python Run.py
```

### 3. 断点续训

修改 `Config.py` 中的 `resume` 参数：

```python
resume = r'./train_wf/ckpt_epoch_50.pth'  # 从 epoch 50 继续训练，若为None则从头(Epoch=1)开始
```

### 4. 推理测试

```python
# Run.py
if __name__ == "__main__":
    cfg = get_default_config()
    # run_train(cfg)
    run_inference(cfg)  # 取消注释这行
```

推理结果将保存在 `infer_result_100/` 目录。

---

## 参考论文

**FaceBoxes: A CPU Real-time Face Detector with High Accuracy**

- 作者：Shifeng Zhang, Xiangyu Zhu, Zhen Lei, Hailin Shi, Xiaobo Wang, Stan Z. Li
- 发表：FG 2018
- PDF：[2018 FaceBoxes.pdf](2018%20FaceBoxes.pdf)
- 官方实现：https://github.com/zisianw/FaceBoxes

---

## 常见问题

### Q1: 训练时显存不足怎么办？

**A**: 减小 `Config.py` 中的 `batch_size`，例如改为 64 或 32。

### Q2: 如何使用自己的数据集？

**A**: 参考 `Loader.py` 中的 `WiderFaceLabelBuiler`，实现类似的数据加载器，确保返回格式为 `(图像路径, [[x1, y1, x2, y2], ...])`。
```Run.py 135行
# TODO 这里替换为你实现的数据加载器
builder = WiderFaceLabelBuiler(
    path=cfg.train_label_path,
    prefix=cfg.train_image_prefix,
)
```

---

## 许可证

本项目仅供学习和研究使用。

---

## 联系方式

如有问题，欢迎提 Issue 或 PR。

---

**祝训练愉快！** 🎉
