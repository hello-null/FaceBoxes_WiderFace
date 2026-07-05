import os, random, cv2, torch, numpy as np
from pathlib import Path
from typing import List
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from Loader import detection_collate, WiderFaceLabelBuiler, WiderFaceDataset
from Model import FaceBoxes
from FaceBoxesLoss import FaceBoxesLoss, decode_boxes, nms, clip_boxes
from Config import Config, get_default_config
from PriorBoxGenerator import FaceBoxesPriorBoxGenerator


def extract_model_state_dict(checkpoint_path: str, output_path: str) -> None:
    """从训练 checkpoint 中单独提取模型权重。

    参数:
        checkpoint_path:
            完整 checkpoint 路径，通常包含 epoch、model_state_dict、optimizer_state_dict。
            例如: './xxxx.pth'
        output_path:
            只保存模型 state_dict 的输出路径。
            例如：'./output_state_dict/xxx.pth'
    """

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, output_path)
    print(f">> 模型权重已保存到: {output_path}")



def visualize_predictions_from_folder(model, cfg: Config, output_dir: str) -> None:
    '''
    随机抽取指定路径下的图像并推理，将推理结果保存至指定路径下
    '''

    ext_list = [".jpg", ".jpeg", ".png", ".bmp"]

    folder = Path(cfg.vis_folder)
    if not folder.exists():
        print(f">> 可视化跳过，文件夹不存在: {cfg.vis_folder}")
        return

    image_files = []
    for ext in ext_list:
        image_files.extend(folder.glob(f"*{ext}"))
        image_files.extend(folder.glob(f"*{ext.upper()}"))

    if not image_files:
        print(f">> 可视化跳过，未找到图片: {cfg.vis_folder}")
        return

    selected_files = image_files if len(image_files) <= cfg.num_samples else random.sample(image_files, cfg.num_samples)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 生成 priors（基于模型实际输入尺寸，如 1024x1024）
    priorbox = FaceBoxesPriorBoxGenerator(cfg.img_size,cfg.feature_maps,cfg.steps,cfg.min_sizes,True,cfg.dense_map,False)
    priors = priorbox.forward().to(cfg.device)

    model.to(cfg.device)
    model.eval()
    with torch.no_grad():
        for img_path in selected_files:

            # 读取图像
            np_src_img = cv2.imread(str(img_path))
            np_src_img = cv2.cvtColor(np_src_img, cv2.COLOR_BGR2RGB)
            orig_h, orig_w = np_src_img.shape[:2]

            # 等比缩放
            np_letterbox_img, _ = WiderFaceDataset.letterbox_transform(image=np_src_img,bboxes=np.array([]),tgt_h=cfg.img_size[0],tgt_w=cfg.img_size[1])

            # 标准化 + 转 tensor
            t_img = WiderFaceDataset.normalize_img(img=np_letterbox_img)
            t_img = torch.unsqueeze(t_img, dim=0) # torch.Size([1, 3, 384, 384])

            out_loc, out_conf = model(t_img.to(cfg.device))

            out_loc = torch.squeeze(out_loc,dim=0)
            out_conf = torch.softmax(out_conf,dim=-1)
            out_conf = torch.squeeze(out_conf, dim=0)

            # decode：将模型输出的偏移量还原成真实框坐标（归一化 0~1）
            boxes = decode_boxes(out_loc, priors, cfg.variance)

            # 提取人脸分数（第2列是人脸概率）
            scores = out_conf.cpu().numpy()[:, 1]
            boxes = boxes.cpu().numpy()  #   np(21824, 4)

            # 过滤低分框
            inds = np.where(scores > cfg.score_thresh)[0]
            boxes = boxes[inds]     #   np (1418, 4)
            scores = scores[inds]   #   np (1418,)

            # 非极大值抑制
            keep_idx = nms(boxes,scores,thresh=cfg.nms_thresh)
            boxes = boxes[keep_idx]
            scores = scores[keep_idx]

            # 校正 + 还原为原始图像
            boxes = clip_boxes(boxes,cfg.img_size[1],cfg.img_size[0],False)
            np_inv_img, boxes = WiderFaceDataset.inverse_letterbox(np_letterbox_img,boxes,orig_h,orig_w,target_size=cfg.img_size)
            detect_boxes = np.hstack([boxes, scores.reshape(-1, 1)])

            # 在原图上画框
            np_inv_img = cv2.cvtColor(np_inv_img, cv2.COLOR_RGB2BGR)
            for i in range(detect_boxes.shape[0]):
                xmin, ymin, xmax, ymax, score = detect_boxes[i]
                xmin, ymin, xmax, ymax = map(int, [xmin, ymin, xmax, ymax])
                cv2.rectangle(np_inv_img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                cv2.putText(np_inv_img, f"{score:.2f}", (xmin, max(ymin - 5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # 保存图像
            save_path = Path(output_dir) / f"result_{img_path.stem}.jpg"
            cv2.imwrite(str(save_path), np_inv_img)
            print(f">> 可视化结果已保存: {save_path}")

    pass


def run_train(cfg: Config) -> None:

    Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(cfg.save_dir) / cfg.log_file_name
    print(f">> 日志文件: {log_path}")
    print(">> Device:", cfg.device)

    # TODO 数据集路径需要自行修改
    builder = WiderFaceLabelBuiler(
        path=cfg.train_label_path,
        prefix=cfg.train_image_prefix,
    )
    dataset_train = WiderFaceDataset(
        builder=builder,
        img_size=cfg.img_size,
        hflip_prob=cfg.hflip_prob,
    )
    pin_memory = bool(cfg.pin_memory) and cfg.device.type == "cuda"
    loader_train = DataLoader(
        dataset_train,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=detection_collate,
        pin_memory=pin_memory,
    )
    print(f">> 数据加载完成, len={len(dataset_train)}")

    model = FaceBoxes(num_classes=cfg.num_classes).to(cfg.device)

    # 全局损失函数
    criterion = FaceBoxesLoss(cfg.overlap_threshold,cfg.neg_pos_ratio,cfg.variance,cfg.loc_weight,True,cfg.min_negatives_when_no_pos)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=cfg.lr_milestones,
        gamma=cfg.lr_gamma,
    )

    start_epoch = 1
    if cfg.resume and os.path.exists(cfg.resume):
        print(f">> 发现 checkpoint: {cfg.resume}，正在加载...")
        checkpoint = torch.load(cfg.resume, map_location=cfg.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        for param_group in optimizer.param_groups:
            param_group["lr"] = cfg.lr
        start_epoch = int(checkpoint["epoch"]) + 1
        print(f">> 从 epoch {checkpoint['epoch']} 继续训练")
    else:
        print(">> 从头开始训练")

    # 生成所有先验框
    priorbox = FaceBoxesPriorBoxGenerator(cfg.img_size,cfg.feature_maps,cfg.steps,cfg.min_sizes,True,cfg.dense_map,False)
    with torch.no_grad():
        priors = priorbox.forward()
        priors = priors.to(cfg.device)
    '''
    tensor([[-16., -16.,  16.,  16.],
            [ -8., -16.,  24.,  16.],
            [  0., -16.,  32.,  16.],
            ...                    ]]
    '''
    # print(priors[:20,:])
    # print(priors.shape)
    # exit()

    for epoch in range(start_epoch, cfg.total_epoch + 1):
        model.train()
        running = {
            'cls_loss':0,
            'loc_loss':0,
            'loss':0,
            'num_pos':0,
            'num_neg':0,
            'num_cls':0
        }

        for images, bboxes, params in tqdm(loader_train, desc=f"[{epoch}/{cfg.total_epoch}]"):

            # print(images.shape) # torch.Size([4, 3, 1024, 1024])
            # print(bboxes) # [tensor[N,4], tensor[M,4], tensor[K,4], tensor[L,4]]
            # print(params) # [{'orig_h': 1536, 'orig_w': 2048}, ... {} ]
            # exit()

            loc, conf = model(images.to(cfg.device))
            # print(loc)
            # print(loc.shape, conf.shape) # torch.Size([4, 21824, 4]) torch.Size([4, 21824, 2])
            # exit()

            outputs_ = [loc, conf]
            targets_ = [
                bboxes[idx].to(cfg.device) # [[x1 y1 x2 y2],[],...]
                for idx in range(images.shape[0])
            ]

            # print(priors.shape)
            # print(priors[:20,:])
            # print(targets_[0].shape,targets_[0])
            # exit()

            loss_info = criterion(outputs_, priors, targets_)

            loss = loss_info['loss']

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running["cls_loss"] += float(loss_info['cls_loss'].detach().cpu().item())
            running["loc_loss"] += float(loss_info['loc_loss'].detach().cpu().item())
            running["loss"]     += float(loss_info['loss'].detach().cpu().item())
            running["num_pos"]  += float(loss_info['num_pos'].detach().cpu().item())
            running["num_neg"]  += float(loss_info['num_neg'].detach().cpu().item())
            running["num_cls"]  += float(loss_info['num_cls'].detach().cpu().item())

        num_steps = max(len(loader_train), 1)
        avg = {name: value / num_steps for name, value in running.items()}

        info = f"epoch={epoch:03d} lr={optimizer.param_groups[0]['lr']:.6f} " + str(avg) + ' \n'
        print(info)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(info)

        scheduler.step()

        # 每个 epoch 保存少量可视化结果，方便观察模型是否在学习。
        if epoch == 1 or epoch % cfg.vis_interval == 0:
            visualize_predictions_from_folder(
                model=model,
                cfg=cfg,
                output_dir=str(Path(cfg.save_dir) / f"epoch_{epoch:03d}/"),
            )
        # 保存模型权重
        if epoch == 1 or epoch % cfg.pth_save_interval == 0:
            checkpoint_path = Path(cfg.save_dir) / f"ckpt_epoch_{epoch}.pth"
            checkpoint_path = str(checkpoint_path)
            torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                }, checkpoint_path)
            print(f">> checkpoint 已保存: {checkpoint_path}")

    # 保存模型最后一次权重
    final_path = Path(cfg.save_dir) / "ckpt_final.pth"
    final_path = str(final_path)
    torch.save({
            "epoch": cfg.total_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }, final_path)
    print(f">> 最终模型已保存: {final_path}")
    print('>>训练结束')


def run_inference(cfg: Config):
    '''
    模型推理，读取cfg.resume值作为模型推理的权重，其他参数见Config.py文件中Config类参数解析
    '''
    model = FaceBoxes(num_classes=cfg.num_classes).to(cfg.device)
    state_dict = torch.load(cfg.resume, map_location=cfg.device)
    model.load_state_dict(state_dict['model_state_dict'], strict=True)
    model.eval()

    visualize_predictions_from_folder(
        model=model, cfg=cfg, output_dir="./infer_result_100/"
    )

    pass

if __name__ == "__main__":


    cfg = get_default_config()

    # 训练
    # run_train(cfg)

    # 推理，需要使用时取消注释
    run_inference(cfg)

    # Linux下训练完成后自动关机
    # os.system("/usr/bin/shutdown")
    pass

