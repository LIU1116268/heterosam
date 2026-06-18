# -*- coding: utf-8 -*-
"""
MedSegX 训练脚本 - 支持单卡/多卡自适应切换
"""

import argparse
import os
join = os.path.join
import numpy as np
import random
import torch
import torch.nn as nn
import sys
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import Resize
from tqdm import tqdm
import time
from segment_anything.build_sam_modal import sam_model_registry
from segment_anything import sam_model_checkpoint
from segment_anything.utils.transforms import ResizeLongestSide
from model.medsam_modal import MedSAM
from model.medsegx3 import MedSegX,MoEAdaptMLPBlock
from data.dataset import GeneralMedSegDB
from data.datainfo import modal_dict, modal_map
from utils.loss import DiceBCELoss
from utils.logger import get_logger
from utils.metric import SegmentMetrics
from torch.utils.flop_counter import FlopCounterMode
# --- 种子设置 ---
seed = 2026
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.empty_cache()
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# --- 参数解析 ---
parser = argparse.ArgumentParser("MedSegX training", add_help=False)
parser.add_argument("--checkpoint", type=str, default="./playground/SAM")
parser.add_argument("--model_type", type=str, default="vit_b")
parser.add_argument("--task_name", type=str, default="MedSegX3")
parser.add_argument("--method", type=str, default="medsegx")#medsegx
parser.add_argument("--bottleneck_dim", type=int, default=16)
parser.add_argument("--embedding_dim", type=int, default=16)
parser.add_argument("--expert_num", type=int, default=3)
# 修改 argparse 部分
parser.add_argument(
    "--data_path",
    type=str,
    nargs='+',
    default=[
"/home/xyycyc/student/llqcuda0/XSingleAll"
             ]
)
parser.add_argument("--device_ids", type=int, default=[3], nargs='+', help="指定的GPU ID列表")
parser.add_argument("--work_dir", type=str, default="./playground")
parser.add_argument("--num_epochs", type=int, default=50)
parser.add_argument("--batch_size", type=int, default=24)
parser.add_argument("--num_workers", type=int, default=16)
parser.add_argument("--resume", type=str, default=None)#./playground/MedSegX3/model_latest.pth
parser.add_argument("--lr", type=float, default=0.0001)
parser.add_argument("--weight_decay", type=float, default=0.01)
parser.add_argument("--use_amp", action="store_true", default=False)

import cv2
import monai.metrics as monai_metrics

# 测试可视化：3D 体数据取前景中间层及其前后 interval 层作为 3 通道
VIS_SLICE_INTERVAL = 3
VIS_N_SAMPLES = 10  # 每个子数据集可视化前 N 张（不随机）


def _is_hwc_volume(arr):
    """(H, W, C) 多通道 2D，而非 (D, H, W) 体数据。"""
    return arr.ndim == 3 and arr.shape[-1] in (1, 3, 4)


def _volume_center_and_neighbors(gts, depth, interval=VIS_SLICE_INTERVAL):
    """
    3D 体数据：在有前景的层中取中间层为锚点，再取 anchor±interval 共 3 层（边界裁剪）。
    返回 (idx_prev, idx_center, idx_next)，GT 使用 idx_center。
    """
    center = depth // 2
    if gts.ndim >= 3 and gts.shape[0] == depth:
        fg_indices = np.where(np.any(gts > 0, axis=tuple(range(1, gts.ndim))))[0]
        if len(fg_indices) > 0:
            center = int(fg_indices[len(fg_indices) // 2])
    indices = []
    for offset in (-interval, 0, interval):
        indices.append(int(np.clip(center + offset, 0, depth - 1)))
    return indices[0], indices[1], indices[2]


def _normalize_img(img):
    img = img.astype(np.float32)
    img_min, img_max = img.min(), img.max()
    if img_max > img_min:
        return (img - img_min) / (img_max - img_min)
    return img * 0.0


def _resize_pair(img, gt, target_size):
    if img.shape[:2] != target_size:
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(gt, target_size, interpolation=cv2.INTER_NEAREST)
    return img, gt


class VisMedSegDB(GeneralMedSegDB):
    """
    仅用于 pretrain3 测试可视化：
    - 2D / RGB NPZ：按原图通道输出
    - 3D 体数据：前景中间层 ± interval 三层堆成 3 通道，GT 取中间层
    """

    def _parse_task_labels(self, task):
        parts = task.split('-')
        modal_str = parts[0]
        organ_str = ''.join(parts[1:]) if len(parts) > 1 else ""
        m_idx = modal_map[modal_dict[modal_str]]
        l1, l2, l3, l4 = self._get_organ_indices(organ_str)
        return m_idx, l1, l2, l3, l4

    def _img_to_vis_tensor(self, img):
        """(H,W)->(3,H,W); (H,W,C)->(C,H,W) 最多 3 通道。"""
        if img.ndim == 2:
            chw = np.stack([img, img, img], axis=0)
        elif img.ndim == 3:
            chw = np.transpose(img[:, :, :3], (2, 0, 1))
            if chw.shape[0] == 1:
                chw = np.repeat(chw, 3, axis=0)
        else:
            raise ValueError(f"Unexpected img ndim: {img.ndim}")
        return torch.from_numpy(chw).float()

    def __getitem__(self, index):
        try:
            data_pair = np.load(self.file_names[index])
            imgs_raw = data_pair['imgs']
            gts_raw = data_pair['gts']
        except Exception as e:
            print(f"Error loading {self.file_names[index]}: {e}")
            return self.__getitem__((index + 1) % len(self))

        is_volume_stack = False
        task = self.task_names[index]

        if imgs_raw.ndim == 2:
            img = _normalize_img(imgs_raw)
            gt = gts_raw
            if gt.ndim == 3 and gt.shape[-1] == 1:
                gt = gt[:, :, 0]
        elif imgs_raw.ndim == 3:
            if _is_hwc_volume(imgs_raw):
                img = imgs_raw
                if img.shape[-1] == 1:
                    img = img[:, :, 0]
                img = _normalize_img(img)
                gt = gts_raw
                if gt.ndim == 3 and gt.shape[-1] == 1:
                    gt = gt[:, :, 0]
            else:
                depth = imgs_raw.shape[0]
                i0, ic, i2 = _volume_center_and_neighbors(gts_raw, depth)
                slices = [_normalize_img(imgs_raw[i]) for i in (i0, ic, i2)]
                img = np.stack(slices, axis=0)  # (3, H, W)
                gt = gts_raw[ic]
                if gt.ndim == 3 and gt.shape[-1] == 1:
                    gt = gt[:, :, 0]
                is_volume_stack = True
        elif imgs_raw.ndim == 4:
            depth = imgs_raw.shape[0]
            i0, ic, i2 = _volume_center_and_neighbors(gts_raw, depth)
            slices = []
            for i in (i0, ic, i2):
                slc = imgs_raw[i]
                if slc.ndim == 3 and slc.shape[-1] == 1:
                    slc = slc[:, :, 0]
                slices.append(_normalize_img(slc))
            img = np.stack(slices, axis=0)
            gt = gts_raw[ic]
            if gt.ndim == 3 and gt.shape[-1] == 1:
                gt = gt[:, :, 0]
            is_volume_stack = True
        else:
            raise ValueError(f"Unsupported imgs shape: {imgs_raw.shape}")

        if gt.max() > 1:
            gt = (gt > 0).astype(np.uint8)

        if is_volume_stack:
            # (3, H, W) 体数据邻域切片
            resized = []
            for c in range(3):
                r_img, r_gt = _resize_pair(img[c], gt, self.target_size)
                resized.append(r_img)
                gt = r_gt
            img_tensor = torch.from_numpy(np.stack(resized, axis=0)).float()
            vis_mode = "volume_stack"
            vis_gray_idx = 1
        else:
            img, gt = _resize_pair(img, gt, self.target_size)
            if gt.max() > 1:
                gt = (gt > 0).astype(np.uint8)
            img = _normalize_img(img)
            img_tensor = self._img_to_vis_tensor(img)
            vis_mode = "gray"
            vis_gray_idx = 0

        if gt.max() > 1:
            gt = (gt > 0).astype(np.uint8)

        y_indices, x_indices = np.where(gt > 0)
        if len(x_indices) > 0:
            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)
        else:
            x_min, y_min, x_max, y_max = 0, 0, self.target_size[1], self.target_size[0]
        box = np.array([x_min, y_min, x_max, y_max])

        try:
            m_idx, l1, l2, l3, l4 = self._parse_task_labels(task)
        except (KeyError, IndexError, NameError):
            m_idx, l1, l2, l3, l4 = 0, 0, 0, 0, 0

        return {
            "img": img_tensor,
            "box": torch.from_numpy(box).float(),
            "modal": torch.tensor(m_idx).long(),
            "organ": torch.tensor([l1, l2, l3, l4]).long(),
            "name": self.file_names[index],
            "vis_mode": vis_mode,
            "vis_gray_idx": vis_gray_idx,
        }, torch.from_numpy(gt).long().unsqueeze(0)


def compute_best_dsc_hd95_per_batch(mask_bin, label, num_outputs, eps=1e-7):
    """
    与 train swin.py 一致：多输出中选 DSC 最优一路，并计算对应 HD95。
    mask_bin: (B, num_outputs, H, W), label: (B, 1, H, W)
    """
    batch_size = label.shape[0]
    best_dsc_list, best_hd95_list = [], []
    for b in range(batch_size):
        gt_sample = label[b:b + 1]
        gt_np = gt_sample.squeeze().cpu().numpy()
        best_dsc = -1.0
        best_hd95 = 50.0
        for i in range(num_outputs):
            pred_sample = mask_bin[b:b + 1, i:i + 1]
            pred_np = pred_sample.squeeze().cpu().numpy()
            inter = (pred_sample * gt_sample).sum()
            union = pred_sample.sum() + gt_sample.sum()
            dice_val = ((2. * inter + eps) / (union + eps)).item()
            if dice_val > best_dsc:
                best_dsc = dice_val
                if not np.any(gt_np) and not np.any(pred_np):
                    best_hd95 = 0.0
                elif not np.any(gt_np) or not np.any(pred_np):
                    best_hd95 = 50.0
                else:
                    hd95_tensor = monai_metrics.compute_hausdorff_distance(
                        pred_sample.unsqueeze(0), gt_sample.unsqueeze(0), percentile=95
                    )
                    best_hd95 = hd95_tensor.item()
        best_dsc_list.append(best_dsc)
        best_hd95_list.append(best_hd95)
    return best_dsc_list, best_hd95_list


def calculate_medsam_flops(model, input_size=(1, 3, 256, 256), device="cuda:2"):
    model.eval()
    model = model.to(device)

    # 1. 严格按照你的 DataLoader (GeneralMedSegDB) 格式构造 dummy 字典
    # 包含了 img, box, modal, organ 等全部模型前向可能需要的 key
    dummy_data = {
        'img':   torch.randn(input_size).to(device),
        'box':   torch.tensor([[0., 0., 128., 128.]]).repeat(input_size[0], 1).to(device), # 适配 Batch Size
        'modal': torch.tensor([0]).repeat(input_size[0]).to(device),
        'organ': torch.zeros((input_size[0], 4), dtype=torch.long).to(device),
    }

    # 2. 开启 FLOPs 计数器 (移除了过时的 mods 参数警告)
    flop_counter = FlopCounterMode(model, depth=2)
    with flop_counter:
        with torch.no_grad():
            # 传入模型实际期待的字典对象
            _ = model(dummy_data)

    total_flops = flop_counter.get_total_flops()
    gflops = total_flops / 1e9

    print(f"\n====== FLOPs 详细统计 ======")
    print(f"Total FLOPs: {gflops:.2f} G")
    print(f"============================")
    return gflops
def compute_fps_cpu(model, input_size=(1, 3, 256, 256), warmup=20, repeat=100):
    """
    在 CPU 上测量完整模型推理 FPS。
    使用中位数而非均值，过滤掉调度抖动带来的异常值。
    """
    cpu_model = model.cpu().eval()

    dummy = {
        'img':   torch.randn(input_size),
        'box':   torch.tensor([[0., 0., 128., 128.]]),
        'modal': torch.tensor([0]),
        'organ': torch.zeros((input_size[0], 4), dtype=torch.long),
    }

    # 预热（增加到20次，让CPU频率稳定、缓存热起来）
    with torch.no_grad():
        for _ in range(warmup):
            _ = cpu_model(dummy)

    # 逐次计时，收集每次耗时
    latencies = []
    with torch.no_grad():
        for _ in range(repeat):
            start = time.perf_counter()
            _ = cpu_model(dummy)
            end = time.perf_counter()
            latencies.append(end - start)

    # 去掉最高10%和最低10%，取中间部分的均值
    latencies = sorted(latencies)
    trim = int(repeat * 0.1)
    stable_latencies = latencies[trim: repeat - trim]
    avg_latency = sum(stable_latencies) / len(stable_latencies)
    fps = 1.0 / avg_latency

    # 搬回原设备
    device = next(model.parameters()).device
    model.to(device)

    return fps
def count_effective_parameters(model):
    """
    计算当前阶段等效的【可训练核心参数量】。
    1. 如果参数的 requires_grad 为 False（被冻结或被剪枝），不计入。
    2. 模态专家组（ModalityExpertGroup）在训练时虽然都求导，但账面等效只计入 1 个专家的参数量。
    """
    # 统一解除 DataParallel 包装
    m_raw = model.module if isinstance(model, nn.DataParallel) else model

    total_params = 0

    # 1. 专门扫描所有 MoEAdaptMLPBlock，处理专家部分的特殊等效计数
    for name, module in m_raw.named_modules():
        if isinstance(module, MoEAdaptMLPBlock):
            # ---- A. 结构专家 (MultiScale, Pinwheel, Expert3) ----
            for i, expert in enumerate(module.experts):
                # 只有当前需要训练（requires_grad=True）且未被剪枝的专家才计入
                if module.pruned_mask[i] < 0.5:
                    # 检查该专家内部第一个有参数的层是否需要梯度（代表整个专家是否被冻结）
                    # 也可以直接遍历专家内部所有参数
                    for p in expert.parameters():
                        if p.requires_grad:
                            total_params += p.numel()

            # ---- B. 模态专家组 (ModalityExpertGroup) ----
            if hasattr(module, 'modality_expert_group'):
                meg = module.modality_expert_group
                # 检查模态专家组是否在当前阶段被整体冻结
                # 12个专家是对称的，直接拿第 0 个专家来代表这组专家的单体参数量
                one_expert = meg.experts[0]

                # 只有当它处于可训练状态时，才计入【1个】专家的参数量
                is_training = any(p.requires_grad for p in one_expert.parameters())
                if is_training:
                    one_expert_params = sum(p.numel() for p in one_expert.parameters())
                    total_params += one_expert_params

            # ---- C. Block 内部的其他公共组件 (如各种 Gate 线性层) ----
            for child_name, child_module in module.named_children():
                if child_name not in ['experts', 'modality_expert_group']:
                    for p in child_module.parameters():
                        if p.requires_grad:
                            total_params += p.numel()

    # 2. 累加模型中所有其他标准层 (如 SAM 的 Backbone、Embedding、Mask Decoder 等) 的可训练参数
    for param_name, param in m_raw.named_parameters():
        if not param.requires_grad:
            continue

        # 过滤掉刚才已经在 MoE 块内部特殊算过的专家参数和组件
        is_expert_param = any(keyword in param_name for keyword in [
            'mlp.experts.',
            'modality_expert_group.',
            'mlp.adapter_input_embed',
            'mlp.adapter_gate',
            'mlp.adapter_organ_gate'
        ])

        if not is_expert_param:
            total_params += param.numel()

    return total_params
import datetime
def log_test_results(file_path, pos_list, dsc_score, other_metrics=None):
    """
    pos_list: 当前的 pos 数组, 如 [6, 7, 8, 10]
    dsc_score: 测试集算出的 DSC 指标
    """
    # 检查文件是否存在，如果不存在则创建并写表头
    file_exists = os.path.isfile(file_path)

    with open(file_path, "a", encoding="utf-8") as f:
        # 如果是新文件，先写一行标题（可选）
        if not file_exists:
            f.write("Time | Pos_Config | Test_DSC | Remarks\n")
            f.write("-" * 60 + "\n")

        # 获取当前时间
        curr_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 写入数据
        log_line = f"{curr_time} | {pos_list} | DSC: {dsc_score:.4f} | {other_metrics if other_metrics else ''}\n"
        f.write(log_line)
        print(f"Results saved to {file_path}")
def count_trainable_parameters(model):
    """
    计算模型当前的可训练参数量
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable_params
@torch.no_grad()
def manage_moa_experts_phased(model, current_epoch, check_epochs=[8, 16, 24,32,40], threshold=0.01):
    if current_epoch not in check_epochs:
        return

    params_before = count_trainable_parameters(model)
    print(f"\n[PHASED PRUNING] Epoch {current_epoch}: 启动专家考核...")
    print(f"清理前可训练参数量: {params_before:,}")

    pruned_count = 0

    for name, module in model.named_modules():
        if isinstance(module, MoEAdaptMLPBlock):
            scores = module.running_gate_avg
            for i in range(module.expert_num):
                # 检查得分是否低于阈值 且 尚未被裁剪
                if scores[i] < threshold and module.pruned_mask[i] < 0.5:
                    print(f"  >>> 层 {name}: 专家 {i} (得分:{scores[i]:.4f}) -> [物理删除]")

                    # 1. 更新物理掩码
                    module.pruned_mask[i] = 1.0
                    module.running_gate_avg[i] = 0.0

                    # 2. 彻底关闭该专家的梯度 (修正点)
                    # 直接访问 experts 列表中的第 i 个专家模型
                    target_expert = module.experts[i]
                    for param in target_expert.parameters():
                        param.requires_grad = False

                    pruned_count += 1

    params_after = count_trainable_parameters(model)
    if pruned_count > 0:
        reduction = params_before - params_after
        print(f"清理完成！本次共删除 {pruned_count} 个专家模块。")
        print(f"清理后可训练参数量: {params_after:,} (减少了: {reduction:,})")
    else:
        print("本次考核没有专家被删除，参数量保持不变。")
    print("-" * 50 + "\n")
def main(args):
    # 1. 动态设置主 GPU
    main_gpu = args.device_ids[0]
    device = torch.device(f"cuda:{main_gpu}")
    # 2. 模型初始化
    checkpoint_path = join(args.checkpoint, sam_model_checkpoint[args.model_type])
    sam_model = sam_model_registry[args.model_type](image_size=256, keep_resolution=True, checkpoint=checkpoint_path)

    if args.method == "medsam":
        model = MedSAM(sam_model).to(device)
    elif args.method == "medsegx":
        model = MedSegX(sam_model, args.bottleneck_dim, args.embedding_dim, args.expert_num).to(device)
    else:
        raise NotImplementedError(f"Method {args.method} not implemented!")

    dsc_metric = SegmentMetrics(["dsc"]).to(device)

    # 3. 动态并行包装
    if len(args.device_ids) > 1:
        print(f"检测到多卡请求，启动 DataParallel 模式: IDs {args.device_ids}")
        model = nn.DataParallel(model, device_ids=args.device_ids)
        dsc_metric = nn.DataParallel(dsc_metric, device_ids=args.device_ids)
    else:
        print(f"启动单卡模式: GPU {main_gpu}")

    # --- 关键：定义一个统一访问接口 ---
    # 这样后续代码访问模型内部属性时，不需要手动写 .module
    m_raw = model.module if isinstance(model, nn.DataParallel) else model

    # --- 日志与监控 ---
    work_dir = join(args.work_dir, args.task_name)
    os.makedirs(work_dir, exist_ok=True)
    log_writer = SummaryWriter(log_dir=work_dir)
    logger = get_logger(log_file=os.path.join(work_dir, 'output.log'))

    logger.info(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    effective_params = count_effective_parameters(model)
    logger.info(f"⚡ 推理有效参数量 (仅计入单路模态专家): {effective_params:,}")
    # gflops = calculate_medsam_flops(m_raw, input_size=(1, 3, 256, 256), device=device)
    # print("flops",gflops)
    # init_fps = compute_fps_cpu(m_raw)
    # m_raw.to(device)  # compute_fps_cpu 会把模型搬到 CPU，测完搬回
    # logger.info(f"[初始]  CPU FPS: {init_fps:.2f}")

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)
    criterion = DiceBCELoss(sigmoid=True, squared_pred=True, reduction='none')

    # --- 数据加载 ---
    train_dataset = GeneralMedSegDB(args.data_path, split='train')
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_dataset = GeneralMedSegDB(args.data_path, split='val')
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    test_dataset = GeneralMedSegDB(args.data_path, split='test')
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )


    # 使用统一接口获取 img_size
    img_size = m_raw.sam.image_encoder.img_size
    img_transform = Resize((img_size, img_size), antialias=True)
    box_transform = ResizeLongestSide(img_size)

    # --- 恢复训练 ---
    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        checkpoint = torch.load(args.resume, map_location=device,weights_only=True)
        start_epoch = checkpoint["epoch"] + 1
        m_raw.load_parameters(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

    scaler = torch.cuda.amp.GradScaler() if args.use_amp else None

    # --- 训练循环 ---
    best_dsc = 0
    loss_log, dsc_log = [], []

    for epoch in range(start_epoch, args.num_epochs):
        # manage_moa_experts_phased(m_raw, epoch)
        model.train()
        epoch_loss = 0
        pbar_train = tqdm(train_dataloader, desc=f"Epoch [{epoch}/{args.num_epochs}] Train")

        for step, (data, label) in enumerate(pbar_train):
            optimizer.zero_grad()
            # 数据预处理
            if data["img"].shape[-1] != img_size:
                data["box"] = box_transform.apply_boxes_torch(
                data["box"].reshape(-1, 2, 2),
                data["img"].shape[-2:]).reshape(-1, 4)
                data["img"] = img_transform(data["img"])

            data = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
            label = label.to(device, non_blocking=True)

            # 前向传播
            if args.use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    mask_pred = model(data)
            else:
                mask_pred = model(data)

            # 插值对齐
            if mask_pred.shape[-1] != label.shape[-1]:
                mask_pred = F.interpolate(mask_pred, size=label.shape[-1], mode="bilinear", antialias=True)

            # 多尺度 Loss 计算 (SAM 特性)
            losses = []
            num_outputs = m_raw.sam.mask_decoder.num_multimask_outputs
            for i in range(num_outputs):
                loss_i = criterion(mask_pred[:, i].unsqueeze(1).float(), label)
                losses.append(loss_i)
            sample_losses = torch.stack(losses, dim=0).min(dim=0)[0]  # 形状: (B,)
            loss = sample_losses.mean()

            if args.use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            epoch_loss += loss.item()
            pbar_train.set_postfix({"loss": f"{loss.item():.4f}"})

        # --- 保存逻辑 (使用 m_raw 确保保存的是干净的权重) ---
        save_dict = {
            "model": m_raw.save_parameters(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
        }
        torch.save(save_dict, join(work_dir, "model_latest.pth"))

        # --- 验证阶段 ---
        model.eval()
        epoch_dsc, total_count = 0, 0
        num_outputs = m_raw.sam.mask_decoder.num_multimask_outputs

        # 定义一个微小的平滑项，防止除以 0
        eps = 1e-7

        with torch.no_grad():
            for data, label in tqdm(val_dataloader, desc="Validating"):
                data = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in
                        data.items()}
                label = label.to(device, non_blocking=True).float()  # 确保是 float

                mask_pred = model(data)
                if mask_pred.shape[-1] != label.shape[-1]:
                    mask_pred = F.interpolate(mask_pred, size=label.shape[-1], mode="bilinear", antialias=True)

                # 将预测转换为二值掩码 (B, num_outputs, H, W)
                mask_bin = (torch.sigmoid(mask_pred) > 0.5).float()

                # 1. 逐样本计算多输出中最优的 DSC
                # 这种方法比直接调用 dsc_metric 更安全，因为它在样本维度添加了 eps
                batch_size = label.shape[0]
                best_dsc_per_sample = torch.zeros(batch_size).to(device)

                for i in range(num_outputs):
                    pred_i = mask_bin[:, i, :, :].unsqueeze(1)  # 形状: (B, 1, H, W)

                    # 计算交集和并集
                    intersection = (pred_i * label).sum(dim=(2, 3))  # (B, 1)
                    union = pred_i.sum(dim=(2, 3)) + label.sum(dim=(2, 3))  # (B, 1)

                    # --- 核心修复：添加 eps 防止 NaN ---
                    # 当预测和标签都全黑时，dice = (0 + eps) / (0 + eps) = 1.0
                    dice_i = (2. * intersection + eps) / (union + eps)
                    dice_i = dice_i.squeeze()  # (B,)

                    # 取每个样本在多个输出中的最大值
                    best_dsc_per_sample = torch.max(best_dsc_per_sample, dice_i)

                epoch_dsc += best_dsc_per_sample.sum().item()
                total_count += batch_size

        # 2. 计算平均 DSC，增加 total_count 的安全检查
        avg_dsc = epoch_dsc / total_count if total_count > 0 else 0.0

        if avg_dsc > best_dsc:
            best_dsc = avg_dsc
            torch.save(save_dict, join(work_dir, "model_best.pth"))

        # 检查 avg_dsc 是否依然为 NaN (理论上添加 eps 后不会发生)
        if np.isnan(avg_dsc):
            logger.error(f"Epoch {epoch}: 警告！AVG DSC 仍为 NaN。请检查数据标签是否包含异常值。")
        else:
            logger.info(
                f"Epoch {epoch}: Loss={epoch_loss / (step + 1):.4f}, DSC={avg_dsc:.4f} (Samples: {total_count})")
    # ==========================================
    # 训练结束后加载 best 模型进行最终测试
    # ==========================================
    logger.info("=" * 30)
    logger.info("Training Finished. Starting Final Evaluation on Test Set...")
    best_ckpt_path = join(work_dir, "model_best.pth")

    if os.path.exists(best_ckpt_path):
        eps = 1e-7
        checkpoint = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        m_raw.load_parameters(checkpoint["model"])
        num_outputs = m_raw.sam.mask_decoder.num_multimask_outputs
        logger.info(f"Best model loaded from Epoch {checkpoint['epoch']}")
        model.eval()

        # ==========================================
        # 可视化工具函数（已禁用，训练结束仅做指标评估）
        # ==========================================
        if False:
            VIS_N_SAMPLES = 10

            def tensor_to_display_rgb(img_tensor, vis_mode="gray", vis_gray_idx=0):
                """CHW -> 灰度 RGB uint8；3D 体数据只显示中间切片，避免伪彩色。"""
                img = img_tensor.cpu().float().numpy()
                if img.shape[0] == 1:
                    gray = img[0]
                elif vis_mode == "volume_stack":
                    gray = img[min(vis_gray_idx, img.shape[0] - 1)]
                elif np.allclose(img[0], img[1], atol=1e-3) and np.allclose(img[1], img[2], atol=1e-3):
                    gray = img[0]
                else:
                    gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
                gray_u8 = (gray * 255.0).clip(0, 255).astype(np.uint8)
                return cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)

            def overlay_mask_on_image(img_np, mask_np, color=(0, 255, 0), alpha=0.45):
                overlay = img_np.copy().astype(np.float32)
                color_arr = np.array(color, dtype=np.float32)
                mask_bool = mask_np > 0.5
                overlay[mask_bool] = overlay[mask_bool] * (1 - alpha) + color_arr * alpha
                return overlay.clip(0, 255).astype(np.uint8)

            def draw_box(img_np, box, color=(0, 255, 255), thickness=2):
                x0, y0, x1, y1 = [int(round(v)) for v in box]
                h, w = img_np.shape[:2]
                x0, x1 = int(np.clip(x0, 0, w - 1)), int(np.clip(x1, 0, w - 1))
                y0, y1 = int(np.clip(y0, 0, h - 1)), int(np.clip(y1, 0, h - 1))
                cv2.rectangle(img_np, (x0, y0), (x1, y1), color, thickness)
                return img_np

            def put_dsc_text(img_np, dsc_val, font_scale=0.8, thickness=2):
                text = f"DSC: {dsc_val:.4f}"
                position = (8, 32)
                cv2.putText(img_np, text, position,
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                            (0, 0, 0), thickness + 2, cv2.LINE_AA)
                cv2.putText(img_np, text, position,
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                            (255, 255, 0), thickness, cv2.LINE_AA)
                return img_np

            def visualize_subset(dataset_paths, split_name, vis_dir, n_samples=VIS_N_SAMPLES):
                os.makedirs(join(vis_dir, "image"), exist_ok=True)
                os.makedirs(join(vis_dir, "mask"), exist_ok=True)
                os.makedirs(join(vis_dir, "gt"), exist_ok=True)
                os.makedirs(join(vis_dir, "pred"), exist_ok=True)

                full_dataset = VisMedSegDB(dataset_paths, split=split_name)
                total = len(full_dataset)
                if total == 0:
                    return

                indices = list(range(min(n_samples, total)))
                subset = Subset(full_dataset, indices)
                loader = DataLoader(subset, batch_size=1, shuffle=False, num_workers=0)

                model.eval()
                with torch.no_grad():
                    for sample_idx, (data, label) in enumerate(loader):
                        vis_mode = data.pop("vis_mode")[0]
                        vis_gray_idx = int(data.pop("vis_gray_idx")[0].item())

                        if data["img"].shape[-1] != img_size:
                            data["box"] = box_transform.apply_boxes_torch(
                                data["box"].reshape(-1, 2, 2),
                                data["img"].shape[-2:]
                            ).reshape(-1, 4)
                            data["img"] = img_transform(data["img"])

                        box_np = data["box"][0].cpu().numpy()
                        img_vis = tensor_to_display_rgb(
                            data["img"][0], vis_mode=vis_mode, vis_gray_idx=vis_gray_idx)

                        data = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                                for k, v in data.items()}
                        label = label.to(device, non_blocking=True).float()

                        mask_pred = model(data)
                        if mask_pred.shape[-1] != label.shape[-1]:
                            mask_pred = F.interpolate(
                                mask_pred, size=label.shape[-1], mode="bilinear", antialias=True)

                        mask_bin = (torch.sigmoid(mask_pred) > 0.5).float()
                        gt_np = label[0, 0].cpu().numpy()

                        best_dsc_val = 0.0
                        best_pred_np = np.zeros_like(gt_np)
                        for i in range(num_outputs):
                            pred_i = mask_bin[0, i].cpu().numpy()
                            inter = (pred_i * gt_np).sum()
                            union = pred_i.sum() + gt_np.sum()
                            dsc_i = float((2. * inter + eps) / (union + eps))
                            if dsc_i > best_dsc_val:
                                best_dsc_val = dsc_i
                                best_pred_np = pred_i

                        H, W = gt_np.shape
                        fname = f"sample_{sample_idx:02d}.png"

                        if img_vis.shape[0] != H or img_vis.shape[1] != W:
                            img_vis = cv2.resize(img_vis, (W, H), interpolation=cv2.INTER_LINEAR)
                            scale_x = W / img_size
                            scale_y = H / img_size
                            box_np = box_np * np.array([scale_x, scale_y, scale_x, scale_y])

                        cv2.imwrite(
                            join(vis_dir, "image", fname),
                            cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR)
                        )

                        mask_uint8 = (best_pred_np * 255).astype(np.uint8)
                        cv2.imwrite(join(vis_dir, "mask", fname), mask_uint8)

                        gt_overlay = overlay_mask_on_image(img_vis.copy(), gt_np, color=(0, 255, 0), alpha=0.45)
                        cv2.imwrite(
                            join(vis_dir, "gt", fname),
                            cv2.cvtColor(gt_overlay, cv2.COLOR_RGB2BGR)
                        )

                        pred_overlay = overlay_mask_on_image(
                            img_vis.copy(), best_pred_np, color=(255, 80, 80), alpha=0.45)
                        pred_overlay = draw_box(pred_overlay, box_np, color=(0, 255, 255), thickness=2)
                        short_side = min(H, W)
                        font_scale = max(0.5, short_side / 400.0)
                        pred_overlay = put_dsc_text(pred_overlay, best_dsc_val,
                                                    font_scale=font_scale, thickness=2)
                        cv2.imwrite(
                            join(vis_dir, "pred", fname),
                            cv2.cvtColor(pred_overlay, cv2.COLOR_RGB2BGR)
                        )

        # --------------------------------------------------
        # 1. 整体测试
        # --------------------------------------------------
        test_dsc, test_hd95, test_total = 0, 0, 0
        with torch.no_grad():
            for data, label in tqdm(test_dataloader, desc="Final Testing (Overall)"):
                data = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                        for k, v in data.items()}
                label = label.to(device, non_blocking=True).float()
                mask_pred = model(data)
                if mask_pred.shape[-1] != label.shape[-1]:
                    mask_pred = F.interpolate(mask_pred, size=label.shape[-1], mode="bilinear", antialias=True)
                mask_bin = (torch.sigmoid(mask_pred) > 0.5).float()
                batch_size = label.shape[0]
                best_dsc_list, best_hd95_list = compute_best_dsc_hd95_per_batch(
                    mask_bin, label, num_outputs, eps)
                test_dsc += sum(best_dsc_list)
                test_hd95 += sum(best_hd95_list)
                test_total += batch_size

        final_test_res = test_dsc / test_total if test_total > 0 else 0.0
        final_hd95_res = test_hd95 / test_total if test_total > 0 else 0.0
        logger.info(f"Final Test DSC (Overall): {final_test_res:.4f}")
        logger.info(f"Final Test HD95 (Overall): {final_hd95_res:.4f}")

        # --------------------------------------------------
        # 2. 收集子数据集路径，按模态分组
        # --------------------------------------------------
        from collections import defaultdict

        modal_to_paths = defaultdict(list)
        all_subdataset_paths = []  # [(子数据集名, 完整路径), ...]

        for root_path in args.data_path:
            if not os.path.isdir(root_path):
                continue
            for sub in sorted(os.listdir(root_path)):
                sub_full = join(root_path, sub)
                if not os.path.isdir(sub_full):
                    continue
                if not os.path.isdir(join(sub_full, "test")):
                    continue
                modal_key = sub.split("-")[0]
                modal_to_paths[modal_key].append(sub_full)
                all_subdataset_paths.append((sub, sub_full))

        # --------------------------------------------------
        # 3. 按模态分组评估
        # --------------------------------------------------
        modal_results = {}
        modal_hd95_results = {}

        for modal_key, path_list in sorted(modal_to_paths.items()):
            logger.info(f"\n[Modal: {modal_key}] 评估子集: {[os.path.basename(p) for p in path_list]}")

            modal_test_dataset = GeneralMedSegDB(path_list, split='test')
            if len(modal_test_dataset) == 0:
                logger.info(f"  -> 跳过（无测试样本）")
                continue

            modal_test_loader = DataLoader(
                modal_test_dataset, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True)

            modal_dsc, modal_hd95, modal_total = 0, 0, 0
            with torch.no_grad():
                for data, label in tqdm(modal_test_loader, desc=f"Testing [{modal_key}]", leave=False):
                    data = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                            for k, v in data.items()}
                    label = label.to(device, non_blocking=True).float()
                    mask_pred = model(data)
                    if mask_pred.shape[-1] != label.shape[-1]:
                        mask_pred = F.interpolate(mask_pred, size=label.shape[-1], mode="bilinear", antialias=True)
                    mask_bin = (torch.sigmoid(mask_pred) > 0.5).float()
                    batch_size = label.shape[0]
                    best_dsc_list, best_hd95_list = compute_best_dsc_hd95_per_batch(
                        mask_bin, label, num_outputs, eps)
                    modal_dsc += sum(best_dsc_list)
                    modal_hd95 += sum(best_hd95_list)
                    modal_total += batch_size

            modal_avg = modal_dsc / modal_total if modal_total > 0 else 0.0
            modal_avg_hd95 = modal_hd95 / modal_total if modal_total > 0 else 0.0
            modal_results[modal_key] = modal_avg
            modal_hd95_results[modal_key] = modal_avg_hd95
            logger.info(f"  -> [{modal_key}] DSC: {modal_avg:.4f}, HD95: {modal_avg_hd95:.4f}  (samples: {modal_total})")

            # --------------------------------------------------
            # 4. 可视化（已禁用）
            # --------------------------------------------------
            if False:
                vis_base = join(work_dir, "visualizations", modal_key)
                for sub_path in path_list:
                    sub_name = os.path.basename(sub_path)
                    vis_dir = join(vis_base, sub_name)
                    logger.info(f"  -> 生成可视化 [{sub_name}] ...")
                    visualize_subset([sub_path], 'test', vis_dir, n_samples=VIS_N_SAMPLES)
                    logger.info(f"  -> 可视化已保存至 {vis_dir}")

        # ==========================================

    log_writer.close()

if __name__ == "__main__":
    args = parser.parse_args()
    main(args)