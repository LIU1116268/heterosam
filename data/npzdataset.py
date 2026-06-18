

import random
import zipfile
from pathlib import Path
import numpy as np
import cv2
import torch
from os.path import basename

# 假设 datainfo.py 文件已在 Python 路径中，且包含所需的字典和映射
from .datainfo import *


class NpzDataset(torch.utils.data.Dataset):
    # 定义需要跳过的分割关键词
    _SPLIT_KEYWORDS = {'train', 'test', 'val'}

    def _get_task_name_from_path(self, current_path: Path):
        """
        根据路径获取任务名。如果当前目录名是分割关键词，则跳到上级目录。
        然后从目录名 (e.g., 'CT_Skin_train' 或 'Dermoscopy_Skin') 中提取基础任务名 (e.g., 'CT_Skin')。
        """
        path_parts = current_path.parts

        # 1. 确定用于提取任务名的目录名
        name_to_check = path_parts[-1]

        # 如果最末端目录名是分割关键词，则使用倒数第二级的目录名
        if name_to_check.lower() in self._SPLIT_KEYWORDS and len(path_parts) >= 2:
            name_to_check = path_parts[-2]

        # 2. 从目录名中提取基础任务名 (Modal_Organ)
        parts = name_to_check.split('_')
        # 至少需要 Modal_Organ 两个部分，否则使用完整名称
        return f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else name_to_check

    def __init__(self,
                 data_roots,
                 image_size=256,
                 bbox_shift=5,
                 data_aug=True,  # 图像增强
                 limit_samples=False,  # 数量限制
                 max_samples_per_path=200,
                 sample_ratio=1.0,  # 默认加载全部数据
                 ratio_seed=2026):

        # 参数验证
        if limit_samples and max_samples_per_path <= 0:
            raise ValueError("当启用limit_samples时，max_samples_per_path必须为正整数")
        if not 0 < sample_ratio <= 1.0:
            raise ValueError("sample_ratio 必须是(0,1]区间内的浮点数")

        # 统一处理为列表形式并转换为Path对象
        if isinstance(data_roots, str):
            data_roots = [Path(data_roots)]
        elif isinstance(data_roots, (list, tuple)):
            data_roots = [Path(root) for root in data_roots]
        else:
            raise TypeError("data_roots 必须是字符串或路径列表")

        self.sample_ratio = sample_ratio
        self.ratio_seed = ratio_seed
        self.rng = random.Random(ratio_seed)
        self.data_roots = data_roots

        self.file_paths = []
        self.task_names = []  # 存储例如 'CT_Skin' 这样的基础任务名称

        self.image_size = image_size
        self.target_length = image_size
        self.bbox_shift = bbox_shift
        self.data_aug = data_aug
        self.limit_samples = limit_samples
        self.max_samples_per_path = max_samples_per_path

        # 加载文件路径
        for root in self.data_roots:
            root = root.resolve()

            if root.is_file() and root.suffix == '.npz':
                # 情况1: root 本身就是一个 npz 文件
                task_path = root.parent
                self.file_paths.append(str(root))
                self.task_names.append(self._get_task_name_from_path(task_path))

            elif root.is_dir():
                # 情况2: root 是目录

                # --- 尝试在当前目录 (root) 下查找 .npz 文件 (处理 /Dermoscopy_Skin/train 结构) ---
                # 使用 .glob() 查找当前目录下的所有 .npz 文件
                direct_files = sorted(root.glob('*.npz'), key=lambda x: x.name)

                if direct_files:
                    # 如果找到了文件，使用当前目录作为任务路径来提取任务名
                    task_name = self._get_task_name_from_path(root)

                    if self.sample_ratio < 1.0:
                        num_samples = int(len(direct_files) * self.sample_ratio)
                        direct_files = self.rng.sample(direct_files, num_samples)

                    if self.limit_samples:
                        direct_files = direct_files[:self.max_samples_per_path]

                    self.file_paths.extend([str(p) for p in direct_files])
                    self.task_names.extend([task_name] * len(direct_files))

                else:
                    # --- 如果 root 目录下没有文件，则尝试遍历其子目录 (处理 /Dermoscopy_Skin 结构) ---
                    # print(f"No direct .npz files found in {root}, checking subdirectories...")
                    for task_dir in sorted(root.iterdir()):
                        if task_dir.is_dir():
                            current_files = sorted(task_dir.rglob('*.npz'), key=lambda x: x.name)

                            if current_files:
                                # 使用子目录作为任务路径来提取任务名
                                task_name = self._get_task_name_from_path(task_dir)

                                if self.sample_ratio < 1.0:
                                    num_samples = int(len(current_files) * self.sample_ratio)
                                    current_files = self.rng.sample(current_files, num_samples)

                                if self.limit_samples:
                                    current_files = current_files[:self.max_samples_per_path]

                                self.file_paths.extend([str(p) for p in current_files])
                                self.task_names.extend([task_name] * len(current_files))

        assert len(self.file_paths) > 0, "数据集不能为空"
        print("#" * 20)
        print(f"Total number of images: {len(self.file_paths)}")
        print("#" * 20)

    def __len__(self):
        return len(self.file_paths)

    def _get_task_info(self, task):
        """
        提取模态和多级器官/任务信息。
        """
        # 1. 提取模态和器官名称 (e.g., 'CT_Skin' -> modal='CT', organ='Skin')
        modal = task.split('-')[0]
        organ = ('').join(task.split('-')[1:])

        # 2. 移除器官名称末尾的数字（如果存在）
        organ = organ.rstrip('0123456789')

        # 3. 映射模态到索引
        # 使用 .get() 来处理可能缺失的键，返回一个默认值 -1
        modal_idx = modal_map.get(modal_dict.get(modal), -1)

        # 4. 映射器官到多级索引
        organ_level_1, organ_level_2, organ_level_3, organ_level_4 = -1, -1, -1, -1

        # Level 1
        for k, v in organ_level_1_dict.items():
            if organ in v:
                organ_level_1 = organ_level_1_map[k]
                break

        # Level 2
        for k, v in organ_level_2_dict.items():
            if organ in v:
                organ_level_2 = organ_level_2_map[k]
                break

        # Level 3
        for k, v in organ_level_3_dict.items():
            if organ in v:
                organ_level_3 = organ_level_3_map[k]
                break

        # Level 4 (Task Index)
        organ_level_4 = task_idx.get(organ, -1)

        organ_tuple = (organ_level_1, organ_level_2, organ_level_3, organ_level_4)

        return modal_idx, organ_tuple

    def __getitem__(self, index):
        npz_file_path = self.file_paths[index]
        task_name = self.task_names[index]

        try:
            npz = np.load(npz_file_path, 'r', allow_pickle=True)
        except (zipfile.BadZipFile, FileNotFoundError) as e:
            print(f"Error loading file: {npz_file_path}. Error: {e}")
            return self.__getitem__(random.randint(0, len(self) - 1))

        img = npz['imgs']
        gts = npz['gts']

        # 处理3D图像，随机选择一个切片
        if len(gts.shape) > 2:
            # 找到所有包含前景（值 > 0）的切片索引
            # axis=(1, 2) 表示在高度和宽度平面上查找
            z_indices = np.any(gts > 0, axis=(1, 2))
            valid_slice_indices = np.where(z_indices)[0]

            if len(valid_slice_indices) > 0:
                # 优先从有目标的切片中随机选一个
                i = random.choice(valid_slice_indices)
            else:
                # 如果这个 3D 卷真的完全没有标签（异常数据），则随机选一层并打印警告
                print(f"Warning: File {npz_file_path} has no foreground in any slice.")
                i = random.randint(0, gts.shape[0] - 1)
            img = img[i, :, :]
            gts = gts[i, :, :]

        # 转换为3通道 (H, W, 3)
        if len(img.shape) < 3:
            img_3c = np.repeat(img[:, :, None], 3, axis=-1)
        else:
            img_3c = img

        # 调整大小和填充
        img_resize = self.resize_longest_side(img_3c)
        # 归一化到 [0, 1]
        img_resize = (img_resize - img_resize.min()) / np.clip(
            img_resize.max() - img_resize.min(), a_min=1e-8, a_max=None)
        img_padded = self.pad_image(img_resize)
        img_padded = np.transpose(img_padded, (2, 0, 1))  # (3, H, W)

        # 处理gt2D: 随机选择一个非零标签
        gts = np.uint16(gts)
        label_ids = np.unique(gts).tolist()

        try:
            # 移除背景标签 0
            if 0 in label_ids:
                label_ids.remove(0)

            if not label_ids:
                raise ValueError("No foreground labels found.")

            label_id = random.choice(label_ids)
            gt2D = np.uint8(gts == label_id)

            # 1. 获取边界框 (bbox) 逻辑
            y_indices, x_indices = np.where(gt2D > 0)
            if len(x_indices) == 0:
                raise ValueError("Label chosen is empty.")

            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)

            # 2. 添加扰动（bbox_shift）
            H_gt, W_gt = gt2D.shape
            shift = self.bbox_shift

            x_min = max(0, x_min - np.random.randint(0, shift))
            x_max = min(W_gt, x_max + np.random.randint(0, shift))
            y_min = max(0, y_min - np.random.randint(0, shift))
            y_max = min(H_gt, y_max + np.random.randint(0, shift))
            box = np.array([x_min, y_min, x_max, y_max])

            # 缩放和填充 gt2D
            gt2D = cv2.resize(
                gt2D,
                (img_resize.shape[1], img_resize.shape[0]),
                interpolation=cv2.INTER_NEAREST
            ).astype(np.uint8)
            gt2D = self.pad_image(gt2D)
        except (ValueError, IndexError) as e:
            print(f"Warning: Error processing labels in {npz_file_path}. Error: {e}. Retrying...")
            return self.__getitem__(random.randint(0, len(self) - 1))

        # 数据增强（翻转）
        if self.data_aug:
            if random.random() > 0.5:
                img_padded = np.ascontiguousarray(np.flip(img_padded, axis=-1))
                gt2D = np.ascontiguousarray(np.flip(gt2D, axis=-1))
            if random.random() > 0.5:
                img_padded = np.ascontiguousarray(np.flip(img_padded, axis=-2))
                gt2D = np.ascontiguousarray(np.flip(gt2D, axis=-2))

        # 3. 获取模态和器官信息
        modal_idx, organ_tuple = self._get_task_info(task_name)

        return {
            "image": torch.tensor(img_padded).float(),  # (3, 256, 256)
            "gt2D": torch.tensor(gt2D[None, :, :]).long(),  # (1, 256, 256)
            # 注意：这里返回的 box 尺寸是原始 GT 尺寸下的，如果需要在缩放后的图像上使用，需要额外处理
            "box": torch.tensor(box).float(),
            "modal": modal_idx,  # 模态索引
            "organ": torch.tensor(organ_tuple).long(),  # 多级器官索引 (L1, L2, L3, L4)
            "name": npz_file_path  # 完整的文件路径作为名称
        }

    def resize_longest_side(self, image):
        """调整图像长边到目标尺寸"""
        long_side_length = self.target_length
        oldh, oldw = image.shape[0], image.shape[1]
        scale = long_side_length * 1.0 / max(oldh, oldw)
        newh, neww = int(oldh * scale + 0.5), int(oldw * scale + 0.5)
        return cv2.resize(image, (neww, newh), interpolation=cv2.INTER_AREA)

    def pad_image(self, image):
        """填充图像到方形"""
        h, w = image.shape[0], image.shape[1]
        padh = self.image_size - h
        padw = self.image_size - w
        if len(image.shape) == 3:
            return np.pad(image, ((0, padh), (0, padw), (0, 0)), constant_values=0)
        return np.pad(image, ((0, padh), (0, padw)), constant_values=0)
import torch
from torch.utils.data import DataLoader
if __name__ == '__main__':

    # 初始化数据集
    """
CT-COVID
CT-Kidney
CT-Liver
CT-LungCancer
CT-Pancreas
CT-Spleen
Dermoscopy-Skin
Endoscope-Polyp
Fundus-OpticCup
Fundus-OpticDisc
MRI-BrainWholeTumor
MRI-LumbarSpine
MRI-Prostate
OCT-RetinalVessel
PET-LungCancer
US-GlndThyroid
Xray-BreastCancer
Xray-COVID
Xray-Mandible
Xray-Tooth
    """
    data_root = "/home/xyycyc/student/llqcuda0/XSingleAll/Xray-Tooth"
    dataset = NpzDataset(data_roots=data_root)

    # 创建 DataLoader
    batch_size = 2  # 根据需要调整 batch_size
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # 获取第一个 batch
    first_batch = next(iter(dataloader))

    # 输出 modal 和 organ 索引
    modals = first_batch["modal"]
    organs = first_batch["organ"]

    print("Modal 索引:", modals)
    print("Organ 索引:", organs)
