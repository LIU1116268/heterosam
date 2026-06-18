import os
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset
from os.path import join

from .datainfo import *
import os
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset
from os.path import join
# 假设你的映射字典在 datainfo 中
# from .datainfo import *
# class GeneralMedSegDB(Dataset):
#     def __init__(self, data_root, train=True, target_size=(256, 256)):
#         """
#         data_root: 传入 "medseg/" 这一层级
#         train: True 则扫描所有子文件夹下的 /train/，False 则扫描 /test/
#         """
#         self.data_root = data_root
#         self.train = train
#         self.target_size = target_size
#         self.file_names = []
#         self.task_names = []
#
#         target_subdir = "train" if train else "test"
#
#         if not os.path.exists(data_root):
#             print(f"错误: 路径 {data_root} 不存在!")
#             return
#
#         print(f"正在扫描根目录: {data_root} 中的 {target_subdir} 数据...")
#
#         # os.walk 会递归进入每一个子文件夹（如 medseg/CT_Covid, medseg/MR_Liver 等）
#         for root, dirs, files in os.walk(data_root):
#             # 只有当当前遍历到的文件夹名字正好是 'train' 或 'test' 时
#             if os.path.basename(root) == target_subdir:
#                 # 核心逻辑：获取当前 train 文件夹的父目录名
#                 # 例如：root 是 'medseg/CT_Covid/train'
#                 # os.path.dirname(root) 得到 'medseg/CT_Covid'
#                 # os.path.basename(...) 得到 'CT_Covid'，这就是我们要的任务名
#                 task_name = os.path.basename(os.path.dirname(root))
#
#                 # 记录该任务下的所有 npz 文件
#                 count = 0
#                 for f in files:
#                     if f.endswith('.npz'):
#                         self.file_names.append(os.path.join(root, f))
#                         self.task_names.append(task_name)
#                         count += 1
#
#                 if count > 0:
#                     print(f"--- 识别到任务 [{task_name}]: 加载了 {count} 个样本")
#
#         print(f"扫描完毕! 总计加载样本数: {len(self.file_names)}")
#
#     def __len__(self):
#         return len(self.file_names)
#
#     def _get_organ_indices(self, organ):
#         """ 解析器官的 4 个层级索引 """
#         l1, l2, l3, l4 = 0, 0, 0, 0
#         # 清洗名称，去除末尾数字
#         organ_clean = organ.rstrip('0123456789')
#
#         # 遍历层级字典（这些字典应在 data.datainfo 中定义）
#         try:
#             for k, v in organ_level_1_dict.items():
#                 if organ_clean in v:
#                     l1 = organ_level_1_map[k]
#                     break
#             for k, v in organ_level_2_dict.items():
#                 if organ_clean in v:
#                     l2 = organ_level_2_map[k]
#                     break
#             for k, v in organ_level_3_dict.items():
#                 if organ_clean in v:
#                     l3 = organ_level_3_map[k]
#                     break
#             l4 = task_idx.get(organ, 0)
#         except NameError:
#             # 如果 datainfo 没加载好，默认给 0
#             pass
#
#         return l1, l2, l3, l4
#
#     def __getitem__(self, index):
#         # 1. 加载数据
#         try:
#             file_path = self.file_names[index]
#             data_pair = np.load(file_path)
#             imgs_3d = data_pair['imgs']
#             gts_3d = data_pair['gts']
#         except Exception as e:
#             print(f"读取文件失败 {file_path}: {e}")
#             return self.__getitem__((index + 1) % len(self))
#
#         # 2. 切片选择
#         depth = imgs_3d.shape[0]
#         slice_idx = np.random.randint(0, depth) if self.train else depth // 2
#         img = imgs_3d[slice_idx]
#         gt = gts_3d[slice_idx]
#
#         # 3. Resize
#         if img.shape[:2] != self.target_size:
#             img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_LINEAR)
#             gt = cv2.resize(gt, self.target_size, interpolation=cv2.INTER_NEAREST)
#
#         # 4. Bbox 处理
#         y_indices, x_indices = np.where(gt > 0)
#         if len(x_indices) > 0:
#             x_min, x_max = np.min(x_indices), np.max(x_indices)
#             y_min, y_max = np.min(y_indices), np.max(y_indices)
#
#             # 训练时增加扰动
#             if self.train:
#                 H, W = gt.shape
#                 x_min = max(0, x_min - np.random.randint(0, 20))
#                 x_max = min(W, x_max + np.random.randint(0, 20))
#                 y_min = max(0, y_min - np.random.randint(0, 20))
#                 y_max = min(H, y_max + np.random.randint(0, 20))
#         else:
#             x_min, y_min, x_max, y_max = 0, 0, self.target_size[1], self.target_size[0]
#
#         box = np.array([x_min, y_min, x_max, y_max])
#
#         # 5. 解析任务名获取 Modal 和 Organ
#         # 此时 task 可能是 "CT_Covid", "MR_Liver", "PET_Heart" 等
#         task = self.task_names[index]
#         parts = task.split('_')
#         modal_str = parts[0]
#         # 如果名字是 CT_Covid_Heavy，取第一部分之后的所有作为 organ
#         organ_str = ('').join(parts[1:]) if len(parts) > 1 else ""
#
#         # 映射
#         try:
#             # 假设 modal_dict["CT"] -> "Computed Tomography" -> modal_map["Computed Tomography"] -> 1
#             m_idx = modal_map[modal_dict[modal_str]]
#             l1, l2, l3, l4 = self._get_organ_indices(organ_str)
#         except (KeyError, IndexError, NameError):
#             m_idx, l1, l2, l3, l4 = 0, 0, 0, 0, 0
#
#         # 6. 返回 Tensor
#         return {
#             "img": torch.from_numpy(img).float().unsqueeze(0),
#             "box": torch.from_numpy(box).float(),
#             "modal": torch.tensor(m_idx).long(),
#             "organ": torch.tensor([l1, l2, l3, l4]).long(),
#             "name": file_path,
#         }, torch.from_numpy(gt).long().unsqueeze(0)

#单个
class GeneralMedSegDB(Dataset):
    def __init__(self, data_root, split='train', target_size=(256, 256)):
        """
        data_root: 可以是字符串 (单个路径) 或 列表 (多个路径)
        split: 字符串, 可选值为 'train', 'val', 'test'
        target_size: 缩放的目标尺寸
        """
        # 1. 将输入统一转为列表处理
        if isinstance(data_root, str):
            self.data_roots = [data_root]
        else:
            self.data_roots = data_root

        # 将 split 存储为内部状态，以便后续判断是否需要扰动
        self.split = split
        self.target_size = target_size
        self.file_names = []
        self.task_names = []

        # 根据 split 确定要搜索的子目录名
        if split not in ['train', 'val', 'test']:
            raise ValueError("split must be one of ['train', 'val', 'test']")

        target_subdir = split

        for root_path in self.data_roots:
            if not os.path.exists(root_path):
                print(f"Warning: Path {root_path} does not exist! Skipping...")
                continue

            print(f"Searching for {target_subdir} data in {root_path}...")

            # 遍历每个根目录
            for root, dirs, files in os.walk(root_path):
                if os.path.basename(root) == target_subdir:
                    # 获取父目录名作为任务名 (例如：CT_Covid)
                    task_name = os.path.basename(os.path.dirname(root))

                    for f in files:
                        if f.endswith('.npz'):
                            full_path = os.path.join(root, f)
                            self.file_names.append(full_path)
                            self.task_names.append(task_name)

        print(
            f"Successfully loaded total {len(self.file_names)} samples for {split} from {len(self.data_roots)} paths.")

    def __len__(self):
        return len(self.file_names)

    def _get_organ_indices(self, organ):
        """ 解析 4 个层级的器官索引 """
        l1, l2, l3, l4 = 0, 0, 0, 0
        organ_clean = organ.rstrip('0123456789')

        # 注意：这里假设 organ_level_1_dict 等全局映射表已经在外部定义好
        try:
            for k, v in organ_level_1_dict.items():
                if organ_clean in v:
                    l1 = organ_level_1_map[k]
                    break
            for k, v in organ_level_2_dict.items():
                if organ_clean in v:
                    l2 = organ_level_2_map[k]
                    break
            for k, v in organ_level_3_dict.items():
                if organ_clean in v:
                    l3 = organ_level_3_map[k]
                    break
            l4 = task_idx.get(organ, 0)
        except NameError:
            # 如果全局变量未定义，返回全 0 防止崩溃
            pass

        return l1, l2, l3, l4

    def __getitem__(self, index):
        # 1. 加载数据
        try:
            data_pair = np.load(self.file_names[index])
            imgs_3d = data_pair['imgs']
            gts_3d = data_pair['gts']
        except Exception as e:
            print(f"Error loading {self.file_names[index]}: {e}")
            return self.__getitem__((index + 1) % len(self))

        # 2. 切片选择
        depth = imgs_3d.shape[0]
        # 仅在训练模式下使用随机切片，val 和 test 通常使用中间切片保证结果可复现
        if self.split == 'train':
            slice_idx = np.random.randint(0, depth)
        else:
            slice_idx = depth // 2

        img = imgs_3d[slice_idx]
        gt = gts_3d[slice_idx]

        if gt.max() > 1:
            gt = (gt > 0).astype(np.uint8)

            # B. 图像 (Img) 归一化：将像素值映射到 [0, 1]
            # 针对医学图像，建议根据数据本身的最大最小值进行归一化
        img_min = img.min()
        img_max = img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = img * 0.0  # 全黑图处理

        # 3. 统一尺寸
        if img.shape[:2] != self.target_size:
            img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_LINEAR)
            gt = cv2.resize(gt, self.target_size, interpolation=cv2.INTER_NEAREST)
        if gt.max() > 1:
            gt = (gt > 0).astype(np.uint8)

            # B. 图像 (Img) 归一化：将像素值映射到 [0, 1]
            # 针对医学图像，建议根据数据本身的最大最小值进行归一化
        img_min = img.min()
        img_max = img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = img * 0.0  # 全黑图处理

        # 4. 计算 Bbox
        y_indices, x_indices = np.where(gt > 0)
        if len(x_indices) > 0:
            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)
        else:
            x_min, y_min, x_max, y_max = 0, 0, self.target_size[1], self.target_size[0]

        # 5. Bbox 扰动 (仅在训练阶段执行)
        if self.split == 'train':
            H, W = gt.shape
            x_min = max(0, x_min - np.random.randint(0, 20))
            x_max = min(W, x_max + np.random.randint(0, 20))
            y_min = max(0, y_min - np.random.randint(0, 20))
            y_max = min(H, y_max + np.random.randint(0, 20))
        box = np.array([x_min, y_min, x_max, y_max])

        # 6. 解析 Task 标签
        task = self.task_names[index]
        parts = task.split('-')
        modal_str = parts[0]
        organ_str = ('').join(parts[1:]) if len(parts) > 1 else ""

        # 执行映射
        try:
            m_idx = modal_map[modal_dict[modal_str]]
            l1, l2, l3, l4 = self._get_organ_indices(organ_str)
        except (KeyError, IndexError, NameError):
            # m_idx, l1, l2, l3, l4 = 0, 0, 0, 0, 0
            print("Wrong")


        return {
            "img": torch.from_numpy(img).float().unsqueeze(0),
            "box": torch.from_numpy(box).float(),
            "modal": torch.tensor(m_idx).long(),
            "organ": torch.tensor([l1, l2, l3, l4]).long(),
            "name": self.file_names[index],
        }, torch.from_numpy(gt).long().unsqueeze(0)

class TaskMedSegDB(Dataset):
    def __init__(self, data_root, train=True, sequence=False):
        self.data_root = data_root
        self.train = train

        files = sorted(os.listdir(join(data_root, "npy_gts")))
        self.file_names = [join(data_root, "npy_gts", f) for f in files]

        # ID task dataset with the dataset name before the task name
        if "eval/ID" in data_root:
            # modality without multiple sequences
            if not sequence:
                self.task = data_root.split('/')[-1]
            # modality with multiple sequences
            else:
                self.task = data_root.split('/')[-2]
        # OOD task dataset with the dataset name after the task name
        else:
            # modality without multiple sequences
            if not sequence:
                self.task = data_root.split('/')[-3]
            # modality with multiple sequences
            else:
                self.task = data_root.split('/')[-4]

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, index):
        img = np.load(self.file_names[index].replace("npy_gts", "npy_imgs")).transpose(2, 0, 1)
        gt = np.load(self.file_names[index])

        # get bounding box coordinates from gt mask
        y_indices, x_indices = np.where(gt > 0)
        x_min, x_max = np.min(x_indices), np.max(x_indices)
        y_min, y_max = np.min(y_indices), np.max(y_indices)

        # add perturbation to bounding box coordinates
        if self.train:
            H, W = gt.shape
            x_min = max(0, x_min - np.random.randint(0, 20))
            x_max = min(W, x_max + np.random.randint(0, 20))
            y_min = max(0, y_min - np.random.randint(0, 20))
            y_max = min(H, y_max + np.random.randint(0, 20))
        box = np.array([x_min, y_min, x_max, y_max])

        # task with modal_organ format
        task = self.task
        modal = task.split('_')[0]
        organ = ('').join(task.split('_')[1:])

        # map modal and organ to index
        modal = modal_map[modal_dict[modal]]
        # remove spine index
        organ = organ.rstrip('0123456789')
        # body parts
        for k, v in organ_level_1_dict.items():
            if organ in v:
                organ_level_1 = organ_level_1_map[k]
                break
        # body subregions
        for k, v in organ_level_2_dict.items():
            if organ in v:
                organ_level_2 = organ_level_2_map[k]
                break
        # organs and tissues
        for k, v in organ_level_3_dict.items():
            if organ in v:
                organ_level_3 = organ_level_3_map[k]
                break
        # tasks
        organ_level_4 = task_idx[organ]

        data = {
            "img": torch.tensor(img).float(),
            "box": torch.tensor(box).float(),
            "modal": modal,
            "organ": (organ_level_1, organ_level_2, organ_level_3, organ_level_4),
            "name": self.file_names[index],
        }
        return data, torch.tensor(gt[None, :, :]).long()
