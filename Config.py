import torch


class Config:

    '''
    模型包含三个不同的尺寸空间，如果不懂，请阅读论文
    min_sizes[0]表示小目标尺度的锚框尺寸大小: 32x32 64x64 128x128
    min_sizes[1]表示中目标尺度的锚框尺寸大小: 256x256
    min_sizes[2]表示大目标尺度的锚框尺寸大小: 512x512
    '''
    min_sizes = [[32, 64, 128], [256], [512]]

    '''
    steps表示模型每一个尺度的下采样步长
    论文Inception3输出特征图尺寸是32x32，那么它相对于输入图像1024x1024下采样32倍
    论文Conv3_2输出特征图尺寸是16x16，那么它相对于输入图像1024x1024下采样64倍
    论文Conv4_2输出特征图尺寸是8x8，那么它相对于输入图像1024x1024下采样128倍
    '''
    steps = [32, 64, 128]

    '''
    梯度缩放值，目的是让梯度变大，有利于网络学习，具体请见Loss.py encode decode函数
    原理：目标值 = 真实偏移 ÷ variance
    variance[0]表示将x值放大10倍
    variance[1]表示将y值放大5倍
    '''
    variance = [0.1, 0.2]

    '''
    定义每个尺度的密集度，例如key=32 val=4，表示32x32特征图尺度下，密集度为4，即32x32特征图一个像素创建4x4=16个锚框
    '''
    dense_map = {32: 4, 64: 2, 128:1}

    '''
    每个尺度的特征图大小
    '''
    feature_maps = [[32, 32], [16, 16], [8, 8]]

    '''
    是否将生成的提议锚框限制到图像尺寸大小。
    '''
    clip = False

    '''
    坐标损失权重
    '''
    loc_weight = 2.0

    '''
    锚框与真实框IOU大于或等于overlap_threshold将被认为是正样本
    '''
    overlap_threshold = 0.35

    '''
    对于分类任务，负样本最多是正样本的[neg_pos_ratio]倍，防止模型因负样本太多导致坍塌，将所有都认为是背景
    '''
    neg_pos_ratio = 3

    '''
    当没有正样本时负样本最少多少个
    '''
    min_negatives_when_no_pos = 32

    '''
    网络输入图像的尺寸 1024x1024 HxW
    '''
    img_size = (1024, 1024)

    '''
    类别数，2表示背景、人脸
    '''
    num_classes = 2

    '''
    批大小
    '''
    batch_size = 128

    '''
    数据加载器工作线程数
    '''
    num_workers = 4

    '''
    通过数据加载器获取数据时图像水平翻转的概率
    '''
    hflip_prob = 0.5

    '''
    学习率、动量、权重正则化
    '''
    lr = 1e-3
    momentum = 0.9
    weight_decay = 5e-4

    '''
    多阶段学习率衰减，到达这些 epoch 后学习率乘以 lr_gamma。
    例如初始学习率是0.001，40轮后变为0.0001，60轮后变为0.00001，...
    '''
    lr_milestones = [40, 60, 80]
    lr_gamma = 0.1

    '''
    总训练轮次
    '''
    total_epoch = 100

    '''
    中断训练路径。None表示从头训练，即start_epoch=1，否则从resume.epoch+1开始训练
    例如：r'./train_wf/ckpt_epoch_100.pth'
    '''
    resume = None

    '''
    模型训练文件保存路径
    例如[log_file_name]会保存在当前文件夹下
    每一个epoch的验证图像会保存在当前文件夹下
    训练权重会保存在当前文件夹下
    '''
    save_dir = "train_wf"

    '''
    输出日志文件，保存在 [save_dir] / [log_file_name]
    '''
    log_file_name = "training_log.txt"

    '''
    训练设备
    '''
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    '''
    将数据加载到固定内存（pinned memory），加速 CPU 到 GPU 的数据传输，从而提高训练效率。
    '''
    pin_memory = False

    '''
    权重保存间隔，epoch==1时会保存 && epoch%pth_save_interval==0时会保存。
    '''
    pth_save_interval = 1

    '''
    数据加载器需要的数据集路径
    '''
    train_label_path = r"F:\datasets\WIDER_FACE\wider_face_split\wider_face_train_bbx_gt.txt"
    train_image_prefix = r"F:\datasets\WIDER_FACE\WIDER_train\images"

    '''
    训练时，每隔 [vis_interval] epoch从 [vis_folder]中抽取 [num_samples]张图像推理，并将推理结果保存到本地。
    注：epoch==1 && epoch%vis_interval==0时会推理并保存
    '''
    num_samples = 100
    vis_interval = 5
    vis_folder = r"F:\datasets\WIDER_FACE\WIDER_val\images\12--Group"

    '''
    推理时人脸框分数阈值和NMS阈值，只有大于或等于score_thresh的人脸检测框才显示。
    '''
    score_thresh = 0.55
    nms_thresh = 0.5



def get_default_config() -> Config:
    return Config()


# 示例代码
if __name__ == '__main__':

    print(get_default_config())
    pass
