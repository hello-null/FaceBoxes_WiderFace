from typing import Dict, List, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor



def clip_boxes(boxes, img_width, img_height, remove_empty=True):
    """
    将边界框裁剪到图像范围内

    Args:
        boxes: np.ndarray, shape (N, 4), 格式 [x1, y1, x2, y2]
        img_width: float/int, 图像宽度
        img_height: float/int, 图像高度
        remove_empty: bool, 是否删除裁剪后宽高为 0 的无效框（默认 True）

    Returns:
        np.ndarray, 裁剪后的边界框
    """
    boxes = boxes.copy()

    # x1, x2 限制在 [0, img_width]
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, img_width)

    # y1, y2 限制在 [0, img_height]
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, img_height)

    # 可选：删除无效框（裁剪后 x2 <= x1 或 y2 <= y1）
    if remove_empty:
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes = boxes[keep]

    return boxes


def nms(boxes:np.ndarray, scores:np.ndarray, thresh:float=0.3):
    """
    非极大值抑制（NMS）

    Args:
        boxes: np.ndarray, shape (N, 4), 格式 [x1, y1, x2, y2]
        scores: np.ndarray, shape (N,), 对应置信度
        thresh: float, IoU 阈值（默认 0.3）

    Returns:
        keep: np.ndarray, 保留框的索引
    """
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    # 计算每个框的面积
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)

    # 按分数从高到低排序，获取索引
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        # 取出当前分数最高的框
        i = order[0]
        keep.append(i)

        # 计算当前框与剩余所有框的交集坐标
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        # 计算交集宽高
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h

        # 计算 IoU
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        # 只保留 IoU 小于阈值的框（去掉重叠严重的）
        inds = np.where(iou <= thresh)[0]
        order = order[inds + 1]

    return np.array(keep, dtype=np.int64)


def box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """计算两组框之间的 IoU。

    参数：
        boxes1: shape=[N, 4]，格式是 [x1, y1, x2, y2]。
        boxes2: shape=[M, 4]，格式也是 [x1, y1, x2, y2]。

    返回：
        iou: shape=[N, M]。
        iou[i, j] 表示 boxes1 第 i 个框和 boxes2 第 j 个框的重叠程度。

    直观理解：
        IoU = 两个框的交集面积 / 两个框的并集面积。
        完全重合时 IoU=1，完全不相交时 IoU=0。
    """
    assert boxes1.dim() == 2 and boxes1.size(1) == 4, "boxes1 必须是 [N, 4]"
    assert boxes2.dim() == 2 and boxes2.size(1) == 4, "boxes2 必须是 [M, 4]"

    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.size(0), boxes2.size(0)))

    # 左上角取最大值，右下角取最小值，得到两个框交集区域的左上角和右下角。
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])

    # 如果两个框不相交，宽或高会是负数；clamp(min=0) 后交集面积就是 0。
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    area1 = ((boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) *
             (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0))
    area2 = ((boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) *
             (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0))

    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def encode_boxes(matched_gt_boxes: Tensor, priors: Tensor, variances: Sequence[float]) -> Tensor:
    """把真实框编码成网络要学习的 [dx, dy, dw, dh]。

    网络不是直接预测 [x1, y1, x2, y2]，而是预测“真实框相对先验框怎么移动”：
        dx: 真实框中心点 x 相对先验框中心点 x 移动了多少个先验框宽度；
        dy: 真实框中心点 y 相对先验框中心点 y 移动了多少个先验框高度；
        dw: 真实框宽度相对先验框宽度放大或缩小了多少；
        dh: 真实框高度相对先验框高度放大或缩小了多少。

    variances 是 SSD/FaceBoxes 常用的缩放系数，例如 [0.1, 0.2]：
        - variances[0] 控制 dx、dy 的尺度；
        - variances[1] 控制 dw、dh 的尺度。
    """
    assert matched_gt_boxes.shape == priors.shape, "matched_gt_boxes 和 priors 形状必须相同"
    assert len(variances) == 2, "variances 需要两个数，例如 [0.1, 0.2]"

    prior_w = (priors[:, 2] - priors[:, 0]).clamp(min=1e-6)
    prior_h = (priors[:, 3] - priors[:, 1]).clamp(min=1e-6)
    prior_cx = priors[:, 0] + 0.5 * prior_w
    prior_cy = priors[:, 1] + 0.5 * prior_h

    gt_w = (matched_gt_boxes[:, 2] - matched_gt_boxes[:, 0]).clamp(min=1e-6)
    gt_h = (matched_gt_boxes[:, 3] - matched_gt_boxes[:, 1]).clamp(min=1e-6)
    gt_cx = matched_gt_boxes[:, 0] + 0.5 * gt_w
    gt_cy = matched_gt_boxes[:, 1] + 0.5 * gt_h

    dx = (gt_cx - prior_cx) / prior_w / variances[0]
    dy = (gt_cy - prior_cy) / prior_h / variances[0]
    dw = torch.log(gt_w / prior_w) / variances[1]
    dh = torch.log(gt_h / prior_h) / variances[1]
    return torch.stack([dx, dy, dw, dh], dim=1)


def decode_boxes(pred_offsets: Tensor, priors: Tensor, variances: Sequence[float]) -> Tensor:
    """把网络预测的 [dx, dy, dw, dh] 解码回 [x1, y1, x2, y2]。

    这个函数训练 loss 里不一定会用到，但调试和推理时很有用：
    你可以把网络输出还原成真实坐标，再画到图像上检查。
    """
    assert pred_offsets.shape == priors.shape, "pred_offsets 和 priors 形状必须相同"
    assert len(variances) == 2, "variances 需要两个数，例如 [0.1, 0.2]"

    prior_w = (priors[:, 2] - priors[:, 0]).clamp(min=1e-6)
    prior_h = (priors[:, 3] - priors[:, 1]).clamp(min=1e-6)
    prior_cx = priors[:, 0] + 0.5 * prior_w
    prior_cy = priors[:, 1] + 0.5 * prior_h

    dx, dy, dw, dh = pred_offsets.unbind(dim=1)
    pred_cx = dx * variances[0] * prior_w + prior_cx
    pred_cy = dy * variances[0] * prior_h + prior_cy
    pred_w = torch.exp(dw * variances[1]).clamp(max=1e4) * prior_w
    pred_h = torch.exp(dh * variances[1]).clamp(max=1e4) * prior_h

    x1 = pred_cx - 0.5 * pred_w
    y1 = pred_cy - 0.5 * pred_h
    x2 = pred_cx + 0.5 * pred_w
    y2 = pred_cy + 0.5 * pred_h
    return torch.stack([x1, y1, x2, y2], dim=1)


class FaceBoxesLoss(nn.Module):
    """FaceBoxes 的检测损失：分类交叉熵 + 坐标 Smooth L1。

    输入格式：
        predictions 是一个 list：
            predictions[0] 是位置预测 loc，shape=[B, num_anchor, 4]；
            predictions[1] 是分类预测 conf，shape=[B, num_anchor, 2]。
        priors 是所有先验框，shape=[N, 4]，格式是 [x1, y1, x2, y2]，不归一化。
        targets 是 batch 内每张图的真实人脸框列表：
            targets[b] 的 shape=[M, 4]，M 可以每张图不同。

    输出：
        默认返回 (cls_loss, loc_loss)，正好对应“分类损失和坐标回归损失”。
        如果 return_details=True，则返回字典，里面额外带有正样本数、负样本数等调试信息。

    训练流程直观拆解：
        1. 每个先验框和 gt 算 IoU；
        2. IoU 足够高的先验框标成正样本，也就是“人脸”；
        3. IoU 很低的先验框标成负样本，也就是“背景”；
        4. 中间区域忽略，不参与 loss，避免模棱两可样本干扰训练；
        5. 对正样本计算 bbox Smooth L1；
        6. 分类分支使用 hard negative mining，避免海量简单背景框淹没人脸框。
    """

    def __init__(
        self,
        overlap_threshold: float = 0.35,
        neg_pos_ratio: int = 7,
        variances: Sequence[float] = (0.1, 0.2),
        loc_loss_weight: float = 1.0,
        return_details: bool = False,
        min_negatives_when_no_pos: int = 0,
    ) -> None:
        super().__init__()
        self.overlap_threshold = float(overlap_threshold)
        self.neg_pos_ratio = int(neg_pos_ratio)
        self.variances = tuple(float(v) for v in variances)
        self.loc_loss_weight = float(loc_loss_weight)
        self.return_details = bool(return_details)
        self.min_negatives_when_no_pos = int(min_negatives_when_no_pos)

    def forward(
        self,
        predictions: Union[List[Tensor], Tuple[Tensor, Tensor]],
        priors: Tensor,
        targets: List[Tensor],
    ) -> Union[Tuple[Tensor, Tensor], Dict[str, Tensor]]:
        """计算一个 batch 的 FaceBoxes 损失。"""
        loc_data, conf_data = predictions
        self._check_inputs(loc_data, conf_data, priors, targets)

        device = loc_data.device
        dtype = loc_data.dtype
        priors = priors.to(device=device, dtype=dtype)

        batch_size = loc_data.size(0)
        num_priors = priors.size(0)

        # loc_targets 保存每个先验框应该回归到的 [dx, dy, dw, dh]。
        # conf_targets 保存分类标签：1=人脸，0=背景，-1=忽略。
        loc_targets = loc_data.new_zeros((batch_size, num_priors, 4))
        conf_targets = torch.full((batch_size, num_priors), -1, dtype=torch.long, device=device)

        for batch_index in range(batch_size):
            gt_boxes = targets[batch_index].to(device=device, dtype=dtype)
            labels, encoded_boxes = self._match_priors_to_gt(priors, gt_boxes)
            conf_targets[batch_index] = labels
            loc_targets[batch_index] = encoded_boxes

        positive_mask = conf_targets == 1
        num_pos = positive_mask.sum()

        # 计算两种损失
        loc_loss = self._compute_location_loss(loc_data, loc_targets, positive_mask, num_pos)
        cls_loss, negative_mask = self._compute_confidence_loss(conf_data, conf_targets, positive_mask, num_pos)

        if self.return_details:
            '''
            cls_loss: 分类损失
            loc_loss: 检测框坐标损失
            loss: 总损失
            num_pos: 正样本数量，即包含人脸的样本数量
            num_neg: 负样本数量，即不包含人脸的样本数量
            num_cls: 需要分类的样本数量
            '''
            return {
                "cls_loss": cls_loss,
                "loc_loss": loc_loss,
                "loss": cls_loss + self.loc_loss_weight * loc_loss,
                "num_pos": num_pos.detach(),
                "num_neg": negative_mask.sum().detach(),
                "num_cls": (positive_mask | negative_mask).sum().detach(),
            }
        return cls_loss, loc_loss

    def _check_inputs(
        self,
        loc_data: Tensor,
        conf_data: Tensor,
        priors: Tensor,
        targets: List[Tensor],
    ) -> None:
        """检查输入形状，尽早把常见错误用清楚的信息报出来。"""
        assert loc_data.dim() == 3 and loc_data.size(2) == 4, (
            "位置预测必须是 [B, num_anchor, 4]，4 表示 [dx, dy, dw, dh]"
        )
        assert conf_data.dim() == 3 and conf_data.size(2) == 2, (
            "分类预测必须是 [B, num_anchor, 2]，2 表示 [背景分数, 人脸分数]"
        )
        assert loc_data.size(0) == conf_data.size(0), "loc 和 conf 的 batch size 必须一致"
        assert loc_data.size(1) == conf_data.size(1), "loc 和 conf 的 anchor 数必须一致"
        assert priors.dim() == 2 and priors.size(1) == 4, "priors 必须是 [N, 4]"
        assert priors.size(0) == loc_data.size(1), (
            f"priors 数量({priors.size(0)})必须等于网络预测的 anchor 数({loc_data.size(1)})"
        )
        assert len(targets) == loc_data.size(0), "targets 的长度必须等于 batch size"
        for index, boxes in enumerate(targets):
            assert boxes.dim() == 2 and boxes.size(1) == 4, (
                f"targets[{index}] 必须是 [M, 4]，即当前图像的 M 个人脸框"
            )

    def _match_priors_to_gt(self, priors: Tensor, gt_boxes: Tensor) -> Tuple[Tensor, Tensor]:
        """给一张图的每个先验框分配标签和回归目标。

        返回：
            labels: shape=[N]，1=人脸，0=背景，-1=忽略。
            encoded_boxes: shape=[N, 4]，只有正样本位置有有效回归目标。
        """
        num_priors = priors.size(0)
        labels = torch.full((num_priors,), -1, dtype=torch.long, device=priors.device)
        encoded_boxes = priors.new_zeros((num_priors, 4))

        # 没有 gt 的图片可以视为纯背景图。这里把所有先验框都标成背景，
        # 后面 hard negative mining 会决定实际选多少个背景框参与分类损失。
        if gt_boxes.numel() == 0:
            labels[:] = 0
            return labels, encoded_boxes

        overlaps = box_iou(priors, gt_boxes)

        # 对每个 prior，找和它 IoU 最大的 gt。
        best_gt_overlap, best_gt_index = overlaps.max(dim=1)

        # 对每个 gt，找和它 IoU 最大的 prior。
        # 这一步很重要：即使某个小脸没有 prior 达到阈值，也强制给它分配一个最像的 prior，
        # 避免这个 gt 在训练中完全没有正样本。
        best_prior_overlap, best_prior_index = overlaps.max(dim=0)
        for gt_index, prior_index in enumerate(best_prior_index):
            best_gt_overlap[prior_index] = 2.0
            best_gt_index[prior_index] = gt_index

        # FaceBoxes 常用正样本阈值 0.35：IoU >= 阈值就是人脸，否则是背景。
        labels[best_gt_overlap < self.overlap_threshold] = 0
        labels[best_gt_overlap >= self.overlap_threshold] = 1

        positive_mask = labels == 1
        if positive_mask.any():
            matched_boxes = gt_boxes[best_gt_index[positive_mask]]
            encoded_boxes[positive_mask] = encode_boxes(
                matched_gt_boxes=matched_boxes,
                priors=priors[positive_mask],
                variances=self.variances,
            )

        return labels, encoded_boxes

    def _compute_location_loss(
        self,
        loc_data: Tensor,
        loc_targets: Tensor,
        positive_mask: Tensor,
        num_pos: Tensor,
    ) -> Tensor:
        """只对正样本计算坐标回归 Smooth L1 损失。"""
        if positive_mask.any():
            # beta=1.0 是 PyTorch Smooth L1 默认值，写出来是为了让公式更清楚。
            loss = F.smooth_l1_loss(
                loc_data[positive_mask],
                loc_targets[positive_mask],
                beta=1.0,
                reduction="sum",
            )
            return loss / num_pos.clamp(min=1).to(dtype=loss.dtype)

        # 如果一个 batch 没有正样本，就没有框回归监督。
        # 乘 0 的写法可以保证返回值仍然在计算图里，不会影响反向传播。
        return loc_data.sum() * 0.0

    def _compute_confidence_loss(
        self,
        conf_data: Tensor,
        conf_targets: Tensor,
        positive_mask: Tensor,
        num_pos: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """计算分类损失，并执行 hard negative mining。

        hard negative mining 的意思是：
            负样本太多，不能全部拿来训练，否则模型会被大量简单背景主导；
            所以我们只挑分类损失最大的那部分背景框，也就是模型最容易误判的背景框。
        """
        negative_mask = self._select_hard_negatives(conf_data, conf_targets, positive_mask)
        cls_mask = positive_mask | negative_mask

        if cls_mask.any():
            loss = F.cross_entropy(
                conf_data[cls_mask],
                conf_targets[cls_mask],
                reduction="sum",
            )
            normalizer = num_pos.clamp(min=1).to(dtype=loss.dtype)
            return loss / normalizer, negative_mask

        return conf_data.sum() * 0.0, negative_mask

    def _select_hard_negatives(
        self,
        conf_data: Tensor,
        conf_targets: Tensor,
        positive_mask: Tensor,
    ) -> Tensor:
        """为每张图挑选困难负样本。

        例子：
            如果一张图有 10 个正样本，neg_pos_ratio=7，
            那么最多挑 70 个背景框参与分类 loss。
        """
        batch_size, num_priors, _ = conf_data.shape
        negative_mask = torch.zeros((batch_size, num_priors), dtype=torch.bool, device=conf_data.device)

        with torch.no_grad():
            # 每个 anchor 的分类损失。正样本和忽略样本后面会被排除，这里先统一计算。
            safe_targets = conf_targets.clamp(min=0)
            per_anchor_loss = F.cross_entropy(
                conf_data.reshape(-1, 2),
                safe_targets.reshape(-1),
                reduction="none",
            ).reshape(batch_size, num_priors)

            # 正样本和忽略样本不能作为负样本候选。
            per_anchor_loss[positive_mask] = -1
            per_anchor_loss[conf_targets < 0] = -1

            for batch_index in range(batch_size):
                num_pos_this_image = int(positive_mask[batch_index].sum().item())
                num_neg_this_image = int((conf_targets[batch_index] == 0).sum().item())

                if num_pos_this_image > 0:
                    num_neg_keep = self.neg_pos_ratio * num_pos_this_image
                else:
                    # 标准 SSD/FaceBoxes 写法中，没有正样本时通常不选负样本。
                    # 如果训练时包含很多纯背景图，可以把 min_negatives_when_no_pos 设大一点，
                    # 例如 100，让纯背景图也贡献一些分类监督。
                    num_neg_keep = self.min_negatives_when_no_pos

                num_neg_keep = min(num_neg_keep, num_neg_this_image)
                if num_neg_keep <= 0:
                    continue

                _, hard_indices = torch.topk(
                    per_anchor_loss[batch_index],
                    k=num_neg_keep,
                    largest=True,
                )
                negative_mask[batch_index, hard_indices] = True

        return negative_mask


# 示例代码
if __name__ == "__main__":

    batch_size = 2
    num_anchor = 20

    loc = torch.randn(batch_size, num_anchor, 4)
    conf = torch.randn(batch_size, num_anchor, 2)
    priors = torch.rand(num_anchor, 4) * 512

    # 随机生成的框可能 x1>x2，这里整理成合法的 [x1, y1, x2, y2]。
    priors[:, 2:] = torch.maximum(priors[:, :2] + 1.0, priors[:, 2:])

    gt_boxes = [
        torch.tensor([[50.0, 60.0, 140.0, 160.0]]),
        torch.tensor([[200.0, 210.0, 320.0, 360.0], [30.0, 40.0, 80.0, 90.0]]),
    ]

    criterion = FaceBoxesLoss(return_details=True)
    losses = criterion([loc, conf], priors, gt_boxes)
    print(str(losses))


    pass
