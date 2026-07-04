from pathlib import Path
import numpy as np
import random
import torch
import os
import re
from PIL import Image
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
plt.switch_backend('qtagg')
import matplotlib.patches as patches
import cv2

from Config import get_default_config

Tensor = torch.Tensor



'''
数据加载器collate
'''
def detection_collate(batch: Tensor):
    images = torch.stack([item['img'] for item in batch], dim=0)
    bboxes = [item['box'] for item in batch]
    params = [item['param'] for item in batch]
    return images, bboxes, params


def show_tensor_with_boxes(img_tensor, boxes_tensor, title=None, ax=None, box_color='red', linewidth=2):
    """
    显示 PyTorch 图像张量并在其上绘制标注框。

    参数:
        img_tensor  : torch.Tensor, shape (C, H, W), 值域 [0,1] 或 [0,255]
        boxes_tensor: torch.Tensor, shape (N, 4), 绝对坐标 (x1, y1, x2, y2)，范围 [0, W] 和 [0, H]
        title       : str, 可选标题
        ax          : matplotlib.axes.Axes, 若提供则在该轴绘制，否则创建新图
        box_color   : 框颜色，例如 'red', 'green', '#FF0000'
        linewidth   : 框线宽

    返回:
        fig, ax  (如果 ax 为 None 则返回新创建的 fig, ax；否则返回 (None, ax))
    """
    # 处理 GPU 和维度转换
    img_np = img_tensor.detach().cpu().numpy()
    if img_np.ndim == 3 and img_np.shape[0] in [1, 3]:
        img_np = img_np.transpose((1, 2, 0))  # CHW -> HWC
    # 归一化到 [0,1] (若值域为 [0,255] 则自动缩放)
    if img_np.max() > 1.0:
        img_np = img_np / 255.0
    img_np = np.clip(img_np, 0, 1)

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    else:
        fig = None

    ax.imshow(img_np)
    # 绘制标注框
    if boxes_tensor is not None and len(boxes_tensor) > 0:
        # 确保 boxes_tensor 在 CPU 并转为 numpy
        boxes = boxes_tensor.detach().cpu().numpy()
        for (x1, y1, x2, y2) in boxes:
            # 过滤掉无效框 (宽或高 <= 0)
            if x2 > x1 and y2 > y1:
                rect = patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=linewidth, edgecolor=box_color, facecolor='none'
                )
                ax.add_patch(rect)

    if title:
        ax.set_title(title)
    ax.axis('off')
    plt.show()
    return fig, ax


def parse_wider_face_gt(txt_path):
    """
    解析 WIDER Face 的 ground truth 文本文件，提取图片路径和人脸框 xywh。

    参数:
        txt_path: str, wider_face_train_bbx_gt.txt 的完整路径。

    返回:
        dict: 键为图片路径（如 '0--Parade/0_Parade_marchingband_1_849.jpg'），
              值为形状 (N,4) 的列表或 numpy 数组，每行 [x, y, w, h]。
    """
    gt_dict = {}

    with open(txt_path, 'r') as f:
        lines = f.readlines()

    idx = 0
    total_lines = len(lines)
    while idx < total_lines:
        # 1. 读取图片路径（去除首尾空白）
        img_path = lines[idx].strip()
        idx += 1

        if idx >= total_lines:
            break

        # 2. 读取人脸数量
        try:
            num_faces = int(lines[idx].strip())
        except ValueError:
            # 格式错误，跳过（实际数据应无此情况）
            exit(-1)
        idx += 1

        boxes = []
        # 3. 读取 num_faces 行标注
        for _ in range(num_faces):
            if idx >= total_lines:
                break
            parts = lines[idx].strip().split()
            idx += 1

            if len(parts) < 4:
                exit(-1)  # 数据不完整则跳过

            # WIDER 每行格式：
            # x y w h blur expression illumination invalid occlusion pose
            # invalid=1 的框官方标记为无效，继续训练会污染正样本。
            try:
                x, y, w, h = map(float, parts[:4])
                invalid = int(float(parts[7])) if len(parts) > 7 else 0
                if invalid == 1 or w <= 1 or h <= 1:
                    continue
                # WIDER: x, y, w, h -> xyxy
                boxes.append([x, y, x + w, y + h])
            except ValueError:
                exit(-1)

        # 存入字典
        if img_path not in gt_dict:
            gt_dict[img_path] = boxes
        else:
            # 理论上同一路径不应重复，若重复则合并
            gt_dict[img_path].extend(boxes)

    return gt_dict


class WiderFaceLabelBuiler:
    '''
    WiderFace数据集构建器，不包含人脸5个关键点
    这个类主要的功能是能够获取长度，能够获取第[i]个样本的图像路径和对应标签，方便WiderFaceDataset再此基础上封装
    如有其他需求可以模仿该类再实现

    path: wider_face_train_bbx_gt.txt文件路径
    prefix: 路径前缀，如下所示
        prefix/
            0--Parade/
            1--Handshaking/
            ...

     __getitem__返回：
        图像路径 : str
        人脸框(N,4), 4表示[x1 y1 x2 y2],对于不同的图像，N可能不一致
    '''
    def __init__(self, path:str = "./wider_face_train_bbx_gt.txt", prefix:str = r"F:\datasets\WIDER_FACE\WIDER_train\images"):
        assert os.path.exists(path), f'{path}文件不存在'
        self.path = path
        self.img_prefix = prefix
        par = parse_wider_face_gt(path)
        par = { k : v for k, v in par.items() if v} # 过滤无人脸
        self.fileName2box = par
        self.lst_fileName = list(self.fileName2box.keys()) # ['0--Parade/0_Parade_marchingband_1_849.jpg','0--Parade/0_Parade_Parade_0_904.jpg',...]

    def __len__(self):
        return len(self.lst_fileName)

    def __getitem__(self, idx: int = 0):
        path = self.lst_fileName[idx]
        bbox = self.fileName2box[path]
        assert len(bbox) > 0, 'bbox为空'
        path = Path(self.img_prefix) / path
        return str(path), bbox


class WiderFaceDataset(Dataset):
    """
    WIDER FACE人脸检测数据集加载器，需要在构造函数处传入数据集构建器，见 WiderFaceLabelBuiler
    """
    def __init__(self, builder, img_size=(384,384),
                 mean=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225),
                 hflip_prob: float = 0.0):
        self.builder = builder
        self.img_size = img_size # (H,W)
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std  = np.array(std,  dtype=np.float32).reshape(1, 1, 3)
        self.hflip_prob = hflip_prob # 水平翻转概率

    def __len__(self):
        return len(self.builder)

    def __getitem__(self, idx):
        img_path, bboxes = self.builder[idx]    # bboxes: list of [x1, y1, x2, y2]
        assert len(bboxes)>0, 'empty bboxes'

        # 1. 读取图像并转为 RGB
        img = cv2.imread(img_path)
        assert img is not None, f"Image not found: {img_path}"
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img.shape[:2]

        # 2. letterbox 缩放 + 人脸框也同步变换
        canvas, bboxes = self.letterbox_transform(img, bboxes, self.img_size[0], self.img_size[1])

        # 3. 训练增强：随机水平翻转，同时同步更新人脸框坐标
        if self.hflip_prob > 0 and random.random() < self.hflip_prob:
            canvas, bboxes = self.horizontal_flip(canvas, bboxes)

        # 4. 标准化 (ImageNet mean/std) + 转tensor
        t_img = self.normalize_img(canvas,self.mean,self.std)

        t_bboxes = torch.from_numpy(bboxes)

        params = {"orig_h":orig_h, "orig_w":orig_w}
        ret_dict = {"img": t_img, "box": t_bboxes, "param": params}
        return ret_dict

    @staticmethod
    def letterbox_transform(image: np.ndarray, bboxes: np.ndarray, tgt_h: int, tgt_w: int, fill_color: int = 114):
        """
        对图像进行 letterbox 缩放（保持宽高比，灰色填充），
        并相应地调整边界框坐标。

        Args:
            image (np.ndarray): 原始图像，形状 (H, W, 3)，BGR 或 RGB。
            bboxes (list or np.ndarray): 边界框列表，每个框为 [x1, y1, x2, y2]，
                                         坐标相对于原始图像。
            tgt_h: 目标图像高度，按照论文，应该为1024
            tgt_2: 目标图像高度，按照论文，应该为1024
            fill_color: 背景填充颜色

        Returns:
            canvas (np.ndarray): 缩放并填充后的图像，形状 (target_h, target_w, 3)。
            bboxes (np.ndarray): 调整后的边界框坐标，形状 (N, 4)，数据类型 float32。
                                 如果没有框，返回空数组 (0, 4)。
        """
        orig_h, orig_w = image.shape[:2]
        target_w, target_h = tgt_w, tgt_h   # 注意：self.img_size 为 (width, height)

        # 计算缩放比例，保持宽高比
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

        # 缩放图像
        img_resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 创建灰色画布并居中放置缩放图像
        canvas = np.full((target_h, target_w, 3), fill_color, dtype=np.uint8)
        pad_left = (target_w - new_w) // 2
        pad_top = (target_h - new_h) // 2
        canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = img_resized

        # 调整边界框坐标（如果有）
        if len(bboxes) > 0:
            bboxes = np.array(bboxes, dtype=np.float32)
            bboxes[:, [0, 2]] = bboxes[:, [0, 2]] * scale + pad_left
            bboxes[:, [1, 3]] = bboxes[:, [1, 3]] * scale + pad_top
            bboxes[:, [0, 2]] = np.clip(bboxes[:, [0, 2]], 0, target_w - 1)
            bboxes[:, [1, 3]] = np.clip(bboxes[:, [1, 3]], 0, target_h - 1)
            valid = (bboxes[:, 2] > bboxes[:, 0]) & (bboxes[:, 3] > bboxes[:, 1])
            bboxes = bboxes[valid]
        else:
            bboxes = np.zeros((0, 4), dtype=np.float32)

        return canvas, bboxes

    @staticmethod
    def horizontal_flip(image: np.ndarray, bboxes: np.ndarray):
        """
        水平翻转图像，并同步翻转 xyxy 格式的人脸框。
        bboxes: np类型,N行4列,[x1 y1 x2 y2]
        """
        flipped = np.ascontiguousarray(image[:, ::-1, :])
        if len(bboxes) > 0:
            bboxes = bboxes.copy()
            width = image.shape[1]
            x1 = bboxes[:, 0].copy()
            x2 = bboxes[:, 2].copy()
            bboxes[:, 0] = width - x2
            bboxes[:, 2] = width - x1
            bboxes[:, [0, 2]] = np.clip(bboxes[:, [0, 2]], 0, width - 1)
        return flipped, bboxes

    @staticmethod
    def normalize_img(img: np.ndarray, mean: tuple = (0.485, 0.456, 0.406), std: tuple = (0.229, 0.224, 0.225) ) -> torch.Tensor:
        """
        将 HWC 的 numpy 图像（uint8，RGB）转为 CHW 的归一化 Tensor。
        """
        img = img.astype(np.float32) / 255.0
        mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        img = (img - mean) / std
        return torch.from_numpy(img).permute(2, 0, 1).contiguous()

    @staticmethod
    def tensor_to_image(img_tensor: Tensor, mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225)):
        """
        将标准化后的张量（C,H,W）转为 numpy 图像（H,W,C, uint8）
        仅逆标准化，不改变尺寸
        """
        img = img_tensor.permute(1, 2, 0).cpu().numpy()   # -> (H, W, C)
        img = (img * std + mean) * 255.0        # 逆标准化并还原到 0-255
        return np.clip(img, 0, 255).astype(np.uint8)

    @staticmethod
    def inverse_letterbox(letterbox_img: np.ndarray, bboxes: np.ndarray, orig_h: int, orig_w: int, target_size: tuple = None):
        """
        将 letterbox 处理后的图像和框还原到原始图像尺寸。

        Args:
            letterbox_img: (H, W, C) uint8，已经过 letterbox 缩放填充的图像。
            bboxes: (N, 4) 或 list，在 letterbox 图像上的框坐标 [x1, y1, x2, y2]。
            orig_h: 原始图像高度。
            orig_w: 原始图像宽度。
            target_size: 可选，letterbox 的目标尺寸 (target_w, target_h)。
                         若不提供，则默认取 letterbox_img 的宽高。

        Returns:
            orig_img: (orig_h, orig_w, C) uint8，恢复出的原始尺寸图像。
            orig_bboxes: (N, 4) float32，映射回原始坐标的边界框。
        """
        # 确定 letterbox 目标尺寸
        if target_size is None:
            target_w = letterbox_img.shape[1]
            target_h = letterbox_img.shape[0]
        else:
            target_h, target_w = target_size

        # 计算缩放比例和填充量（必须与 forward letterbox 保持一致）
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        pad_left = (target_w - new_w) // 2
        pad_top = (target_h - new_h) // 2

        # 裁剪出有效区域（去除填充）
        valid_img = letterbox_img[pad_top:pad_top + new_h, pad_left:pad_left + new_w]

        # 将有效区域缩放回原始尺寸
        orig_img = cv2.resize(valid_img, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # 还原边界框坐标
        if len(bboxes) > 0:
            bboxes = np.array(bboxes, dtype=np.float32)
            orig_bboxes = np.zeros_like(bboxes)
            # 减去填充，再除以缩放因子
            orig_bboxes[:, [0, 2]] = (bboxes[:, [0, 2]] - pad_left) / scale
            orig_bboxes[:, [1, 3]] = (bboxes[:, [1, 3]] - pad_top) / scale
            # 裁剪到原始图像边界内（防止超出）
            orig_bboxes[:, [0, 2]] = np.clip(orig_bboxes[:, [0, 2]], 0, orig_w - 1)
            orig_bboxes[:, [1, 3]] = np.clip(orig_bboxes[:, [1, 3]], 0, orig_h - 1)
        else:
            orig_bboxes = np.zeros((0, 4), dtype=np.float32)

        return orig_img, orig_bboxes


# 示例
if __name__ == "__main__":

    cfg = get_default_config()
    builder = WiderFaceLabelBuiler(
        path=r"F:\datasets\WIDER_FACE\wider_face_split\wider_face_train_bbx_gt.txt",
        prefix=r"F:\datasets\WIDER_FACE\WIDER_train\images"
    )
    dataset = WiderFaceDataset(builder, img_size=cfg.img_size, hflip_prob=cfg.hflip_prob)

    # 获取一个样本
    for a in range(20):
        dt = dataset[a]
        print("图像张量形状:", dt['img'].shape)           # torch.Size([3, 1024, 1024])
        print("人脸框 (letterbox 坐标):", dt['box'])      # [N,4]，不同图像N可能不相同
        print("原始图像信息:", dt['param'])               # {'orig_h': 1385, 'orig_w': 1024}

        print(dt['box'])
        exit()

        np_letter_img = WiderFaceDataset.tensor_to_image(dt['img'])
        np_letter_box = dt['box'].cpu().numpy()

        show_tensor_with_boxes(torch.tensor(np_letter_img),dt['box'])

        # letterbox逆变换示例
        orig_img, orig_bboxes = WiderFaceDataset.inverse_letterbox(np_letter_img, np_letter_box, dt['param']['orig_h'], dt['param']['orig_w'])
        print("原始图像、坐标:", orig_img.shape, orig_bboxes.shape)
        exit()

    pass