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
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import Resize
from tqdm import tqdm

from segment_anything import sam_model_registry, sam_model_checkpoint
from segment_anything.utils.transforms import ResizeLongestSide
from model.medsam import MedSAM
from model.medsegx2 import MedSegX,MoEAdaptMLPBlock
from data.dataset import GeneralMedSegDB
from utils.loss import DiceBCELoss
from utils.logger import get_logger
from utils.metric import SegmentMetrics

# --- 种子设置 ---
seed = 2025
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
parser.add_argument("--task_name", type=str, default="MedSegX")
parser.add_argument("--method", type=str, default="medsegx")
parser.add_argument("--bottleneck_dim", type=int, default=16)
parser.add_argument("--embedding_dim", type=int, default=16)
parser.add_argument("--expert_num", type=int, default=3)
parser.add_argument("--data_path", type=str, default="./playground/MedSegDB")
parser.add_argument("--device_ids", type=int, default=[0], nargs='+', help="指定的GPU ID列表")
parser.add_argument("--work_dir", type=str, default="./playground")
parser.add_argument("--num_epochs", type=int, default=30)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--num_workers", type=int, default=16)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--weight_decay", type=float, default=0.01)
parser.add_argument("--use_amp", action="store_true", default=False)

def count_trainable_parameters(model):
    """
    计算模型当前的可训练参数量
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable_params
@torch.no_grad()
def manage_moa_experts_phased(model, current_epoch, check_epochs=[1, 15, 25], threshold=0.01):
    """
    专家阶段性考核与物理剪枝
    :param model: 原始模型对象 (m_raw)
    :param current_epoch: 当前轮次
    :param check_epochs: 指定进行考核的轮次列表
    :param threshold: 贡献度阈值，低于此值且未被删除的专家将被清理
    """
    # 无论是否考核，我们都可以在每个 Epoch 结束时打印一次全局平均分（可选）
    # 但为了保持日志整洁，这里仅在考核轮次运行
    if current_epoch not in check_epochs:
        return

    params_before = count_trainable_parameters(model)
    print(f"\n" + "=" * 60)
    print(f" [专家考核启动] Epoch: {current_epoch} | 判定阈值: {threshold}")
    print(f" 清理前总可训练参数量: {params_before:,}")
    print("-" * 60)

    pruned_in_this_epoch = 0
    total_moe_layers = 0

    # 遍历所有模块寻找 MoE 层
    for name, module in model.named_modules():
        if isinstance(module, MoEAdaptMLPBlock):
            total_moe_layers += 1
            scores = module.running_gate_avg  # 这是在 forward 中更新的 EMA 分数

            # 构造当前层的状态字符串用于打印
            score_status = []
            for i in range(module.expert_num):
                s = scores[i].item()
                is_pruned = module.pruned_mask[i] > 0.5
                status_char = "❌" if is_pruned else ("✅" if s >= threshold else "⚠️")
                score_status.append(f"E{i}:{s:.4f}{status_char}")

            # 打印该层的得分细节
            print(f"层: {name:<40} | 得分: {' '.join(score_status)}")

            # 执行剪枝逻辑
            for i in range(module.expert_num):
                # 仅针对 活跃中(mask < 0.5) 且 低贡献(score < threshold) 的专家
                if module.pruned_mask[i] < 0.5 and scores[i] < threshold:
                    # 1. 标记掩码（forward将跳过此专家）
                    module.pruned_mask[i] = 1.0
                    # 2. 强制得分清零，防止干扰后续考核
                    module.running_gate_avg[i] = 0.0
                    # 3. 彻底冻结该专家的权重梯度
                    for param in module.adapter_down[i].parameters():
                        param.requires_grad = False
                    for param in module.adapter_up[i].parameters():
                        param.requires_grad = False

                    pruned_in_this_epoch += 1

    # --- 清理后统计 ---
    params_after = count_trainable_parameters(model)
    print("-" * 60)
    if pruned_in_this_epoch > 0:
        reduction = params_before - params_after
        print(f" [结果] 本次考核共物理删除 {pruned_in_this_epoch} 个专家")
        print(f" [结果] 参数减少: {reduction:,} | 剩余可训练参数: {params_after:,}")
    else:
        print(" [结果] 本次考核无专家被删除，所有活跃专家表现达标。")
    print("=" * 60 + "\n")
def main(args):
    # 1. 动态设置主 GPU
    # 无论输入多少卡，程序逻辑始终以 device_ids[0] 为主卡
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

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)
    criterion = DiceBCELoss(sigmoid=True, squared_pred=True, reduction='none')

    # --- 数据加载 ---
    train_dataloader = DataLoader(
        GeneralMedSegDB(join(args.data_path, "train"), train=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_dataloader = DataLoader(
        GeneralMedSegDB(join(args.data_path, "eval"), train=False),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )

    # 使用统一接口获取 img_size
    img_size = m_raw.sam.image_encoder.img_size
    img_transform = Resize((img_size, img_size), antialias=True)
    box_transform = ResizeLongestSide(img_size)

    # --- 恢复训练 ---
    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        checkpoint = torch.load(args.resume, map_location=device)
        start_epoch = checkpoint["epoch"] + 1
        m_raw.load_parameters(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

    scaler = torch.cuda.amp.GradScaler() if args.use_amp else None

    # --- 训练循环 ---
    best_dsc = 0
    loss_log, dsc_log = [], []

    for epoch in range(start_epoch, args.num_epochs):
        manage_moa_experts_phased(m_raw, epoch)
        model.train()
        epoch_loss = 0
        pbar_train = tqdm(train_dataloader, desc=f"Epoch [{epoch}/{args.num_epochs}] Train")

        for step, (data, label) in enumerate(pbar_train):
            optimizer.zero_grad()

            # 数据预处理
            if data["img"].shape[-1] != img_size:
                data["box"] = box_transform.apply_boxes_torch(data["box"].reshape(-1, 2, 2),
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
            loss = torch.stack(losses, dim=0).min(dim=0)[0].mean()

            # 反向传播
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
        # --- 验证阶段 ---
        model.eval()
        epoch_dsc, total_count = 0, 0
        num_outputs = m_raw.sam.mask_decoder.num_multimask_outputs

        with torch.no_grad():
            for data, label in tqdm(val_dataloader, desc="Validating"):
                data = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in
                        data.items()}
                label = label.to(device, non_blocking=True)

                mask_pred = model(data)
                if mask_pred.shape[-1] != label.shape[-1]:
                    mask_pred = F.interpolate(mask_pred, size=label.shape[-1], mode="bilinear", antialias=True)

                mask = (torch.sigmoid(mask_pred) > 0.5).bool()

                # 1. 逐样本检查，跳过全黑背景
                # label 形状通常是 [B, 1, H, W]
                for b in range(label.shape[0]):
                    if label[b].sum() == 0:
                        # 如果该样本标签全为 0，则跳过，不计入平均值计算
                        continue

                    # 2. 对非空样本计算多输出中最好的 DSC
                    dsc_candidates = []
                    for i in range(num_outputs):
                        # 传入单张图进行计算 [1, 1, H, W]
                        score = dsc_metric(mask[b, i].unsqueeze(0).unsqueeze(0), label[b].unsqueeze(0))["dsc"]
                        dsc_candidates.append(score)

                    # 取多个 Mask 输出中表现最好的那个
                    best_sample_dsc = torch.stack(dsc_candidates).max().item()

                    epoch_dsc += best_sample_dsc
                    total_count += 1

        # 3. 防止除以零（如果整个验证集都是黑的）
        avg_dsc = epoch_dsc / total_count if total_count > 0 else 0.0

        if avg_dsc > best_dsc:
            best_dsc = avg_dsc
            torch.save(save_dict, join(work_dir, "model_best.pth"))

        logger.info(
            f"Epoch {epoch}: Loss={epoch_loss / (step + 1):.4f}, DSC={avg_dsc:.4f} (Valid Samples: {total_count})")

    log_writer.close()


if __name__ == "__main__":
    args = parser.parse_args()
    main(args)