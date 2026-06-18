from matplotlib import pyplot as plt
import random
from os.path import join, isfile, basename
import torch.nn.functional as F
import cv2
import numpy as np
import torch
import zipfile
from pathlib import Path
from torchvision import transforms  # 标准Compose
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader
#基于图像灰度直方统计的自适应阈值分割
#统计优化（最大化前景/背景分离度）
#计算类间方差最大化阈值二值化灰度图像
"""能够返回多项，可以做对比实验,,数量限制，数量比例限制 功能齐全！！！！！！！！！！！！！！！！！！！！！！！！！！"""
def otsu_threshold(image):
    """Compute Otsu threshold for a single grayscale image tensor."""
    hist = torch.histc(image, bins=256, min=0, max=1)
    hist = hist / hist.sum()  # Normalize histogram

    # Compute cumulative sums of histogram
    cumulative_sum = hist.cumsum(dim=0)
    cumulative_mean = (hist * torch.arange(256, device=image.device)).cumsum(dim=0)
    global_mean = cumulative_mean[-1]

    # Compute between-class variance
    between_class_variance = (global_mean * cumulative_sum - cumulative_mean) ** 2 / (
                cumulative_sum * (1 - cumulative_sum) + 1e-8)
    otsu_threshold = between_class_variance.argmax().item() / 255.0

    return otsu_threshold
def generate_otsu_mask(batch_image_tensor, size=(256, 256)):
    """
    Generates Otsu thresholded masks from a batch of tensor images.

    Parameters:
    - batch_image_tensor (torch.Tensor): Batch of input image tensors with shape (batch, 3, H, W).
    - size (tuple): Desired size for the output masks.

    Returns:
    - torch.Tensor: Batch of Otsu thresholded masks as tensors with shape (batch, 1, size[0], size[1]).
    """
    # Check if input is a tensor
    if not isinstance(batch_image_tensor, torch.Tensor):
        raise ValueError("Input image must be a torch.Tensor")

    # Check batch dimensions
    if len(batch_image_tensor.shape) != 4 or batch_image_tensor.shape[1] != 3:
        raise ValueError("Expected input tensor with shape (batch, 3, H, W)")

    batch_size, _, height, width = batch_image_tensor.shape
    resized_batch = F.interpolate(batch_image_tensor, size=size, mode='bilinear', align_corners=False)
    gray_batch = 0.2989 * resized_batch[:, 0, :, :] + 0.5870 * resized_batch[:, 1, :, :] + 0.1140 * resized_batch[:, 2,
                                                                                                    :, :]

    masks = torch.zeros((batch_size, 1, size[0], size[1]), device=batch_image_tensor.device)

    for i in range(batch_size):
        gray_image = gray_batch[i]
        threshold = otsu_threshold(gray_image)
        mask = (gray_image > threshold).float()
        masks[i, 0] = mask

    return masks
class NpzDataset(Dataset):
    def __init__(self,
                 data_roots,
                 points=False,
                 crop_image = False,
                 mask = False,
                 randommask=False,
                 image_size=256,
                 bbox_shift=5,
                 data_aug=True,#图像增强
                 limit_samples=False,#数量限制
                 max_samples_per_path=200,
                 color_aug=False , # 新增色彩增强开关
                 color_jitter_params={'brightness': 0.4, 'contrast': 0.5, 'saturation': 0.4, 'hue': 0.2},
                 sample_ratio=1.0,  # 默认加载全部数据
                 ratio_seed=2026
                 ):

        # 参数验证逻辑改进
        if limit_samples and max_samples_per_path <= 0:
            raise ValueError("当启用limit_samples时，max_samples_per_path必须为正整数")

        # 统一处理为列表形式并转换为Path对象
        if isinstance(data_roots, str):
            data_roots = [Path(data_roots)]
        elif isinstance(data_roots, (list, tuple)):
            data_roots = [Path(root) for root in data_roots]
        else:
            raise TypeError("data_roots 必须是字符串或路径列表")

        # 新增参数验证
        if not 0 < sample_ratio <= 1.0:
            raise ValueError("sample_ratio 必须是(0,1]区间内的浮点数")

        self.sample_ratio = sample_ratio
        self.ratio_seed = ratio_seed
        self.rng = random.Random(ratio_seed)  # 创建独立随机数生成器

        self.data_roots = data_roots
        self.file_paths = []
        self.max_samples = max_samples_per_path  # 存储最大加载数
        self.color_aug = color_aug

        if color_aug:
            self.color_jitter = v2.ColorJitter(**color_jitter_params)

        for root in self.data_roots:
            root = root.resolve()

            if root.is_file() and root.suffix == '.npz':
                self.file_paths.append(str(root))
            elif root.is_dir():
                # 递归查找所有包含npz的目录
                npz_dirs = set()
                for p in root.rglob('*.npz'):
                    npz_dirs.add(str(p.parent))  # 记录所有包含npz的目录路径

                # 对每个包含npz的目录单独处理
                for npz_dir in sorted(npz_dirs):
                    current_files = sorted(Path(npz_dir).glob('*.npz'), key=lambda x: x.name)

                    # 先应用比例控制
                    if sample_ratio < 1.0:
                        num_samples = int(len(current_files) * sample_ratio)
                        # 使用随机抽样保持数据分布
                        current_files = self.rng.sample(current_files, num_samples)

                    # 应用目录级限制
                    if limit_samples:
                        self.file_paths.extend([str(p) for p in current_files[:max_samples_per_path]])
                    else:
                        self.file_paths.extend([str(p) for p in current_files])
        # assert len(self.file_paths) == 108714
        # 方案1：仅检查非空
        assert len(self.file_paths) > 0, "数据集不能为空"

        print("#" * 20)
        print("Total number of images: {0:.2f}K".format(
            len(self.file_paths) / 1e3))
        print("#" * 20)

        self.image_size = image_size
        self.target_length = image_size
        self.bbox_shift = bbox_shift
        self.data_aug = data_aug

        self.points = points
        self.crop_image = crop_image
        self.mask= mask
        self.randommask=randommask
        self.num=10
        self.categories_map = {
            "CT": 0, "MR": 1, "Endoscopy": 2, "XRay": 3, "X-Ray": 3,
            "PET": 4, "Dermoscopy": 5, "Mammography": 6, "Mammo": 6,
            "US": 7, "OCT": 8, "Fundus": 9, "Microscopy": 10, "Microscope": 10
        }

        # 新增图像预处理transform
        self.crop_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize([64, 64],
                              interpolation=transforms.InterpolationMode.BILINEAR,
                              antialias=True)
        ])
        #self.shape_sampler = build_shape_sampler(cfg)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, index):
        npz_file_path = self.file_paths[index]
        try:
            npz = np.load(npz_file_path, 'r', allow_pickle=True)
        except (zipfile.BadZipFile, FileNotFoundError) as e:
            print(f"Error loading file: {npz_file_path}. Error: {e}")
            # 递归调用，尝试获取下一个有效的样本
            return self.__getitem__(random.randint(0, len(self) - 1))
        img_name = basename(npz_file_path).split(".")[0]
        gts = npz['gts']
        img = npz['imgs']
        #%%
        if len(gts.shape) > 2:  ## 3D image若输入为3D体积数据（如CT/MRI），随机选取一个2D切片
            i = random.randint(0, gts.shape[0] - 1)
            img = img[i, :, :]
            gts = gts[i, :, :]
            img_3c = np.repeat(img[:, :, None], 3, axis=-1)  # (H, W, 3)单通道图像通过np.repeat复制为3通道（适配RGB模型输入）
            img_resize = self.resize_longest_side(img_3c)
        else:
            if len(img.shape) < 3:  # 单通道图像通过np.repeat复制为3通道（适配RGB模型输入）
                img_3c = np.repeat(img[:, :, None], 3, axis=-1)
            else:
                img_3c = img
            img_resize = self.resize_longest_side(img_3c)

        gts = np.uint16(gts)

        # Resize归一化shuffle
        img_resize = (img_resize - img_resize.min()) / np.clip(
            img_resize.max() - img_resize.min(), a_min=1e-8,
            a_max=None)  # normalize to [0, 1], (H, W, 3)
        img_padded = self.pad_image(img_resize)  # 填充到256
        # convert the shape to (3, H, W)
        img_padded = np.transpose(img_padded, (2, 0, 1))  # (3, 256, 256)
#%%
        # 新增色彩增强逻辑（需转换为torch.Tensor）
        if self.color_aug:
            img_tensor = torch.from_numpy(img_padded).float()  # 使用from_numpy避免拷贝
            img_tensor = self.color_jitter(img_tensor)
            img_padded = img_tensor.numpy()  # 保持后续流程兼容
        assert np.max(img_padded) <= 1.0 and np.min(
            img_padded) >= 0.0, 'image should be normalized to [0, 1]'

        label_ids = np.unique(gts)
        label_ids = label_ids.tolist()  # 获取所有标签
        #选取非零标签随机
        try:
            label_ids.remove(0)
            label_id = random.choice(label_ids)  # 随机选择非零标签
            gt2D_original = np.uint8(gts == label_id)
            gt2D = cv2.resize(
                gt2D_original,
                (img_resize.shape[1], img_resize.shape[0]),
                interpolation=cv2.INTER_NEAREST
            ).astype(np.uint8)
            gt2D = self.pad_image(gt2D)  # 得到固定尺寸掩码
        except:
            return self.__getitem__(random.randint(0, len(self) - 1))
#%%
        # 数据增强plt
        if self.data_aug:
            if random.random() > 0.5:
                img_padded = np.ascontiguousarray(np.flip(img_padded, axis=-1))
                gt2D = np.ascontiguousarray(np.flip(gt2D, axis=-1))
            if random.random() > 0.5:
                img_padded = np.ascontiguousarray(np.flip(img_padded, axis=-2))
                gt2D = np.ascontiguousarray(np.flip(gt2D, axis=-2))

        try:
            gt2D = np.uint8(gt2D > 0)
            y_indices, x_indices = np.where(gt2D > 0)
            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)
            H, W = gt2D.shape
            x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            x_max = min(W, x_max + random.randint(0, self.bbox_shift))
            y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            y_max = min(H, y_max + random.randint(0, self.bbox_shift))
            bboxes = np.array([x_min, y_min, x_max, y_max])
            instance = np.zeros_like(gt2D)
            instance[y_min:y_max, x_min:x_max] = 1
        except:
            return self.__getitem__(random.randint(0, len(self) - 1))
        # 将包围框分为4象限，每象限随机采样一个前景点坐标（4×2数组）4即4个象限坐标
        # if self.points:
        #     mid_x = (x_min + x_max) // 2
        #     mid_y = (y_min + y_max) // 2
        #     cl = [[y_min, mid_y, x_min, mid_x], [mid_y, y_max, x_min, mid_x],
        #           [mid_y, y_max, mid_x, x_max], [y_min, mid_y, mid_x, x_max]]
        #     coords = []
        #     for i in range(4):
        #         gt2D_tmp = np.zeros((H, W))
        #         gt2D_tmp[cl[i][0]:cl[i][1],
        #         cl[i][2]:cl[i][3]] = gt2D[cl[i][0]:cl[i][1],
        #                              cl[i][2]:cl[i][3]]
        #         y_indices, x_indices = np.where(gt2D_tmp > 0)
        #         if y_indices.size == 0:
        #             coords.append([mid_x, mid_y])
        #         else:
        #             x_point = np.random.choice(x_indices)
        #             y_point = np.random.choice(y_indices)
        #             coords.append([x_point, y_point])
        #     coords = np.array(coords).reshape(4, 2)
        #     points = torch.tensor(coords).float()
        # else:
        #     points = torch.zeros((4, 2)).float()  # 用零填充替代None
        if self.points:
            # 获取掩码区域和非掩码区域的坐标
            y_mask, x_mask = np.where(gt2D > 0)  # 掩码区域坐标
            y_non_mask, x_non_mask = np.where(gt2D == 0)  # 非掩码区域坐标
            num = self.num

            # 确保有足够的点可供选择，如果不足则按顺序复制
            if len(y_mask) < num:
                #print("前景点不足，按顺序复制补足")
                pos_points = np.array([[x_mask[i % len(x_mask)], y_mask[i % len(y_mask)]] for i in range(num)])
            else:
                # 生成 num 个正点（掩码区域）
                pos_indices = np.random.choice(len(y_mask), num, replace=False)  # 随机选择 num 个索引
                pos_points = np.array([[x_mask[i], y_mask[i]] for i in pos_indices])  # 生成正点坐标

            if len(y_non_mask) < 2:
                #print("背景点不足，按顺序复制补足")
                neg_points = np.array(
                    [[x_non_mask[i % len(x_non_mask)], y_non_mask[i % len(y_non_mask)]] for i in range(2)])
            else:
                # 生成 2 个负点（非掩码区域）
                neg_indices = np.random.choice(len(y_non_mask), 2, replace=False)  # 随机选择 2 个索引
                neg_points = np.array([[x_non_mask[i], y_non_mask[i]] for i in neg_indices])  # 生成负点坐标

            # 合并正负点
            points = np.vstack([pos_points, neg_points])  # 10 个点，形状为 (10, 2)
            # 转换为张量
            points = torch.tensor(points).float()
        else:
            # 如果没有点，用零填充
            points = torch.zeros((self.num + 2, 2)).float()

        if self.crop_image:
            mt = img_name.split("_")[0]
            if mt == "2D" or mt == "3D":
                mt = img_name.split("_")[1]
            category_idx = self.categories_map.get(mt, 0)  # 默认返回0（CT类别）
            # 2. 生成image_crop
            try:
                y_indices, x_indices = np.where(gt2D_original > 0)
                x_mino, x_maxo = np.min(x_indices), np.max(x_indices)
                y_mino, y_maxo = np.min(y_indices), np.max(y_indices)

                # 安全裁剪（防止越界）
                h, w = img_3c.shape[:2]
                x_mino, x_maxo = max(0, x_mino), min(w, x_maxo)
                y_mino, y_maxo = max(0, y_mino), min(h, y_maxo)

                crop_img = img_3c[y_mino:y_maxo, x_mino:x_maxo, :]
                crops_64 = self.crop_transform(crop_img).float()  # (3,64,64)

            except:
                crops_64 = torch.zeros((3, 64, 64)).float()
        else:
            crops_64 = torch.zeros((3, 64, 64)).float()  # 用零填充替代None
            category_idx = 0
#阈值
        if self.mask:
        # 生成 Otsu Mask
            img_tensor = torch.tensor(img_padded).float().unsqueeze(0)  # (1, 3, 256, 256)
            otsu_mask = generate_otsu_mask(img_tensor.cpu()).squeeze(0)  # (1, 256, 256)
        else:
            otsu_mask = torch.zeros((1, 256, 256)).float()
#二值化
        if self.randommask:
            random_mask = self.shape_sampler(instance).squeeze().unsqueeze(0).numpy()
        else:
            random_mask = torch.zeros((1, 256, 256)).float()

        return {
            "image":  # 3 256 256
                torch.tensor(img_padded).float(),
            "gt2D":  # 1 256 256
                torch.tensor(gt2D[None, :, :]).long(),
            "coords":  # （4,2）
                points,
            "bboxes":
                torch.tensor(bboxes[None, None, ...]).float(),
            "image_name":
                img_name,
            "new_size":
                torch.tensor(np.array([img_resize.shape[0],
                                       img_resize.shape[1]])).long(),
            "original_size":
                torch.tensor(np.array([img.shape[0], img.shape[1]])).long(),
            "image_crop": crops_64,
            "category_idx": category_idx,
            "masks": otsu_mask,
            "rmasks": random_mask
        }
    def resize_longest_side(self, image):
        """
        Expects a numpy array with shape HxWxC in uint8 format.
        """
        long_side_length = self.target_length
        oldh, oldw = image.shape[0], image.shape[1]
        scale = long_side_length * 1.0 / max(oldh, oldw)
        newh, neww = oldh * scale, oldw * scale
        neww, newh = int(neww + 0.5), int(newh + 0.5)
        target_size = (neww, newh)

        return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)

    def pad_image(self, image):
        """
        Expects a numpy array with shape HxWxC in uint8 format.
        """
        # Pad
        h, w = image.shape[0], image.shape[1]
        padh = self.image_size - h
        padw = self.image_size - w
        if len(image.shape) == 3:  ## Pad image
            image_padded = np.pad(image, ((0, padh), (0, padw), (0, 0)))
        else:  ## Pad gt mask
            image_padded = np.pad(image, ((0, padh), (0, padw)))

        return image_padded


