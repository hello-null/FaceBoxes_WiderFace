from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch

Tensor = torch.Tensor


def _to_hw(size: Union[int, Sequence[int]]) -> Tuple[int, int]:
    """把 int 或 (H, W) 统一转成 (H, W)，方便后面写代码。"""
    if isinstance(size, int):
        return size, size
    assert len(size) == 2, "尺寸必须是 int 或长度为 2 的序列，例如 32 或 (32, 32)"
    return int(size[0]), int(size[1])


class SingleScalePriorBoxGenerator:
    """生成某一个特征图尺度上的先验框。

    这个类只负责一张特征图，例如：
    - 32x32 特征图，每个网格点生成 32x32、64x64、128x128 的先验框；
    - 16x16 特征图，每个网格点生成 256x256 的先验框。

    参数说明：
        feature_size:
            特征图大小，格式是 (H, W)。例如 (32, 32) 表示特征图有 32 行 32 列。
        stride:
            特征图上相邻两个点映射回原图后的距离。比如原图 1024x1024，
            32x32 特征图对应 stride=32，因为 1024 / 32 = 32。
            16x16 特征图对应 stride=64，因为 1024 / 64 = 16。
        anchor_sizes:
            每个位置生成哪些正方形先验框。比如 [32, 64, 128] 会在同一个中心点
            生成三个框，宽高分别是 32、64、128。
        image_size:
            原图大小，格式是 (H, W)。这里只用于 clip=True 时把框裁剪到图像范围内。
        dense_anchor:
            是否使用 FaceBoxes 论文里对小框的 dense anchor 思路。
            True 时，32 尺寸的框会在一个网格内放 4x4 个中心点，64 尺寸的框会放
            2x2 个中心点，较大的框仍然只放 1 个中心点。
            False 时，每个网格点每个尺寸只生成 1 个中心点，逻辑更容易理解。
        dense_map:
            自定义 dense anchor 密度。例如 {32: 4, 64: 2} 表示 32 框每个网格放
            4x4 个中心点，64 框每个网格放 2x2 个中心点。
        clip:
            是否把先验框裁剪到图像内部。训练时通常可以不裁剪；如果你希望所有坐标都
            落在 [0, W] 和 [0, H] 范围内，可以设为 True。
    """

    def __init__(
        self,
        feature_size: Union[int, Sequence[int]],
        stride: int,
        anchor_sizes: Sequence[float],
        image_size: Optional[Union[int, Sequence[int]]] = None,
        dense_anchor: bool = True,
        dense_map: Optional[Dict[int, int]] = None,
        clip: bool = False,
    ) -> None:
        self.feature_size = _to_hw(feature_size)
        self.stride = int(stride)
        self.anchor_sizes = [float(size) for size in anchor_sizes]
        self.image_size = _to_hw(image_size) if image_size is not None else None
        self.dense_anchor = bool(dense_anchor)
        self.dense_map = dense_map or {32: 4, 64: 2}
        self.clip = bool(clip)

    def __call__(
        self,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        return self.forward(device=device, dtype=dtype)

    def forward(
        self,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """返回当前特征图上的所有先验框，形状是 [N, 4]，格式是 [x1, y1, x2, y2]。

        注意：这里返回的是原图像素坐标，没有做归一化。
        例如一个 32x32 的框如果中心点是 (16, 16)，那么框就是 [0, 0, 32, 32]。
        """
        device = device or torch.device("cpu")
        feat_h, feat_w = self.feature_size

        priors: List[Tensor] = []
        for y in range(feat_h):
            for x in range(feat_w):
                for anchor_size in self.anchor_sizes:
                    centers = self._make_centers_for_cell(x, y, anchor_size, device, dtype)
                    half = torch.tensor(anchor_size * 0.5, device=device, dtype=dtype)

                    # 把中心点和边长转换成左上角、右下角坐标。
                    # centers[:, 0] 是中心点 x，centers[:, 1] 是中心点 y。
                    boxes = torch.stack(
                        [
                            centers[:, 0] - half,
                            centers[:, 1] - half,
                            centers[:, 0] + half,
                            centers[:, 1] + half,
                        ],
                        dim=1,
                    )
                    priors.append(boxes)

        if not priors:
            return torch.empty((0, 4), device=device, dtype=dtype)

        priors_tensor = torch.cat(priors, dim=0)
        if self.clip:
            priors_tensor = self._clip_to_image(priors_tensor)
        return priors_tensor

    def _make_centers_for_cell(
        self,
        x: int,
        y: int,
        anchor_size: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """生成一个特征图网格里的中心点。

        普通 anchor：
            中心点在网格中心，例如 stride=32，第 0 列第 0 行中心点是 (16, 16)。

        dense anchor：
            FaceBoxes 为了更好检测小脸，会在一个网格里多放几个小框中心点。
            例如 size=32、density=4 时，一个 32x32 网格里会有 4x4=16 个中心点。
        """
        if self.dense_anchor:
            density = int(self.dense_map.get(int(anchor_size), 1))
        else:
            density = 1

        if density <= 1:
            center_x = (x + 0.5) * self.stride
            center_y = (y + 0.5) * self.stride
            return torch.tensor([[center_x, center_y]], device=device, dtype=dtype)

        # 例如 stride=32、density=4，则 offsets 是 [0, 8, 16, 24]。
        # 也就是在一个 32x32 网格内均匀放 4 个 x 方向中心点和 4 个 y 方向中心点。
        offsets = torch.arange(density, device=device, dtype=dtype) * (self.stride / density)
        base_x = torch.tensor(float(x * self.stride), device=device, dtype=dtype)
        base_y = torch.tensor(float(y * self.stride), device=device, dtype=dtype)
        center_x = base_x + offsets
        center_y = base_y + offsets

        yy, xx = torch.meshgrid(center_y, center_x, indexing="ij")
        return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)

    def _clip_to_image(self, boxes: Tensor) -> Tensor:
        """把框裁剪到图像范围内，避免出现负坐标或超过图像宽高。"""
        if self.image_size is None:
            return boxes
        image_h, image_w = self.image_size
        x1, y1, x2, y2 = boxes.unbind(dim=1)
        x1 = x1.clamp(min=0, max=image_w)
        y1 = y1.clamp(min=0, max=image_h)
        x2 = x2.clamp(min=0, max=image_w)
        y2 = y2.clamp(min=0, max=image_h)
        return torch.stack([x1, y1, x2, y2], dim=1)


class FaceBoxesPriorBoxGenerator:
    """生成 FaceBoxes 多个尺度的全部先验框。

    默认配置对应 FaceBoxes 常见设置：
        - 32x32 特征图：生成 32、64、128 三种尺寸；
        - 16x16 特征图：生成 256 尺寸；
        - 8x8 特征图：生成 512 尺寸。
    """

    def __init__(
        self,
        image_size: Union[int, Sequence[int]] = (1024, 1024),
        feature_maps: Sequence[Union[int, Sequence[int]]] = ((32, 32), (16, 16), (8, 8)),
        steps: Sequence[int] = (32, 64, 128),
        min_sizes: Sequence[Sequence[float]] = ((32, 64, 128), (256,), (512,)),
        dense_anchor: bool = True,
        dense_map: Optional[Dict[int, int]] = None,
        clip: bool = False,
    ) -> None:
        assert len(feature_maps) == len(steps) == len(min_sizes), (
            "feature_maps、steps、min_sizes 的长度必须一致；"
            "例如三个特征图就分别提供三个 stride 和三组 anchor size。"
        )
        self.image_size = _to_hw(image_size)
        self.feature_maps = [_to_hw(size) for size in feature_maps]
        self.steps = [int(step) for step in steps]
        self.min_sizes = [list(sizes) for sizes in min_sizes]
        self.dense_anchor = bool(dense_anchor)
        self.dense_map = dense_map or {32: 4, 64: 2}
        self.clip = bool(clip)

    def __call__(
        self,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        return self.forward(device=device, dtype=dtype)

    def forward(
        self,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """返回所有特征图拼接后的先验框，形状是 [N, 4]，格式是 [x1, y1, x2, y2]。"""
        device = device or torch.device("cpu")
        all_priors: List[Tensor] = []

        for feature_size, step, sizes in zip(self.feature_maps, self.steps, self.min_sizes):
            generator = SingleScalePriorBoxGenerator(
                feature_size=feature_size,
                stride=step,
                anchor_sizes=sizes,
                image_size=self.image_size,
                dense_anchor=self.dense_anchor,
                dense_map=self.dense_map,
                clip=self.clip,
            )
            all_priors.append(generator(device=device, dtype=dtype))

        return torch.cat(all_priors, dim=0) if all_priors else torch.empty((0, 4), device=device, dtype=dtype)


if __name__ == "__main__":

    # 简单例子：32x32 特征图上生成 32、64、128 三种尺寸的框。
    single_generator = SingleScalePriorBoxGenerator(
        feature_size=(32, 32),
        stride=32,
        anchor_sizes=[32, 64, 128],
        image_size=(1024, 1024),
        dense_anchor=True,dense_map={32: 4, 64: 2, 128: 1},clip=False
    )
    priors_32 = single_generator()
    print(priors_32[:20,:])
    print("32x32 特征图先验框数量:", priors_32.shape)

    # 多尺度 FaceBoxes 默认先验框。
    generator = FaceBoxesPriorBoxGenerator(image_size=(1024, 1024))
    priors = generator()
    print("全部先验框数量:", priors.shape)


    pass