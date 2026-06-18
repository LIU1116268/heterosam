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
from model.medsegx import MedSegX
from data.dataset import GeneralMedSegDB
from utils.loss import DiceBCELoss
from utils.logger import get_logger
from utils.metric import SegmentMetrics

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
parser.add_argument("--task_name", type=str, default="MedSAM")
parser.add_argument("--method", type=str, default="medsam")
parser.add_argument("--bottleneck_dim", type=int, default=16)
parser.add_argument("--embedding_dim", type=int, default=16)
parser.add_argument("--expert_num", type=int, default=4)
parser.add_argument(
    "--data_path",
    type=str,
    nargs='+',
    default=[

             ]
)
parser.add_argument("--device_ids", type=int, default=[3], nargs='+', help="指定的GPU ID列表")
parser.add_argument("--work_dir", type=str, default="./playground")
parser.add_argument("--num_epochs", type=int, default=50)
parser.add_argument("--batch_size", type=int, default=24)
parser.add_argument("--num_workers", type=int, default=16)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--lr", type=float, default=0.0001)
parser.add_argument("--weight_decay", type=float, default=0.01)
parser.add_argument("--use_amp", action="store_true", default=False)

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
    # 新增内容：训练结束后加载 best 模型进行最终测试
    # ==========================================
    logger.info("=" * 30)
    logger.info("Training Finished. Starting Final Evaluation on Test Set...")
    best_ckpt_path = join(work_dir, "model_best.pth")

    if os.path.exists(best_ckpt_path):
        checkpoint = torch.load(best_ckpt_path, map_location=device,weights_only=True)
        m_raw.load_parameters(checkpoint["model"])
        logger.info(f"Best model loaded from Epoch {checkpoint['epoch']}")

        model.eval()
        test_dsc, test_total = 0, 0
        with torch.no_grad():
            for data, label in tqdm(test_dataloader, desc="Final Testing"):
                data = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in
                        data.items()}
                label = label.to(device, non_blocking=True).float()
                mask_pred = model(data)
                if mask_pred.shape[-1] != label.shape[-1]:
                    mask_pred = F.interpolate(mask_pred, size=label.shape[-1], mode="bilinear", antialias=True)
                mask_bin = (torch.sigmoid(mask_pred) > 0.5).float()
                batch_size = label.shape[0]
                best_dsc_sample = torch.zeros(batch_size).to(device)
                for i in range(num_outputs):
                    dice_i = (2. * (mask_bin[:, i].unsqueeze(1) * label).sum(dim=(2, 3)) + eps) / \
                             (mask_bin[:, i].unsqueeze(1).sum(dim=(2, 3)) + label.sum(dim=(2, 3)) + eps)
                    best_dsc_sample = torch.max(best_dsc_sample, dice_i.squeeze())
                test_dsc += best_dsc_sample.sum().item()
                test_total += batch_size

        final_test_res = test_dsc / test_total if test_total > 0 else 0.0
        logger.info(f"Final Test DSC: {final_test_res:.4f}")
        # 保存结果到文件
        with open(join(work_dir, "test_result.txt"), "w") as f:
            f.write(f"Best_Epoch: {checkpoint['epoch']}\nFinal_Test_DSC: {final_test_res:.4f}")
        # ==========================================

    log_writer.close()


if __name__ == "__main__":
    args = parser.parse_args()
    main(args)