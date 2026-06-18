import os
join = os.path.join

import math
from typing import Type

import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything.modeling import Sam
from segment_anything.modeling.common import MLPBlock
from data.datainfo import *

#自己的四个
def get_index(map_idx):
    idx = map_idx
    for i in range(list(map_idx.items())[-1][0]):
        if i not in idx:
            idx[i] = 0
    idx = dict(sorted(idx.items(), key=lambda x: x[0]))
    return torch.LongTensor(list(idx.values()))
#改进
class MultiScaleDilatedExpert(nn.Module):
    def __init__(self, d_in, d_out, bn):
        super().__init__()
        # 1. 投影到中间瓶颈维度 (bn)
        self.down = nn.Conv2d(d_in, bn, 1, bias=False)

        # 2. 三路空洞深度卷积 (参数量极低，因为全部使用 3x3 核)
        # 感受野 3x3
        self.conv3 = nn.Conv2d(bn, bn, 3, padding=1, dilation=1, groups=bn, bias=False)
        # 感受野 5x5 (通过 dilation=2 实现)
        self.conv5 = nn.Conv2d(bn, bn, 3, padding=2, dilation=2, groups=bn, bias=False)
        # 感受野 7x7 (通过 dilation=3 实现)
        self.conv7 = nn.Conv2d(bn, bn, 3, padding=3, dilation=3, groups=bn, bias=False)

        self.act = nn.GELU()

        # 3. 融合还原 (将三路 bn 拼接，所以输入是 bn * 3)
        self.up = nn.Conv2d(bn * 3, d_out, 1, bias=False)

    def forward(self, x):
        # 降维
        x = self.down(x)

        # 并行提取多尺度特征
        x3 = self.conv3(x)
        x5 = self.conv5(x)
        x7 = self.conv7(x)

        # 拼接并融合
        # 这样做能让模型同时利用局部细节 (3x3) 和中大范围解剖结构 (5x5, 7x7)
        out = torch.cat([x3, x5, x7], dim=1)
        return self.up(self.act(out))
#2. 局部对比度与边界专家 (Boundary & Texture Expert)
#改进
class PinwheelEdgeExpert(nn.Module):
    def __init__(self, d_in, d_out, bn, k=3):
        super().__init__()
        c_hidden = bn // 4
        self.k = k

        # 1. 条带卷积分支 (关闭内部 padding，手动控制)
        self.cw = nn.Sequential(
            nn.Conv2d(d_in, c_hidden, (1, k), bias=False),
            nn.BatchNorm2d(c_hidden),
            nn.SiLU()
        )
        self.ch = nn.Sequential(
            nn.Conv2d(d_in, c_hidden, (k, 1), bias=False),
            nn.BatchNorm2d(c_hidden),
            nn.SiLU()
        )

        # 2. 结果聚合 (2x2 改为 1x1，或者修正 2x2 的对齐)
        # 为了绝对安全，建议聚合层使用 1x1 卷积，这样不会再次改变尺寸
        self.cat_conv = nn.Sequential(
            nn.Conv2d(c_hidden * 4, d_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_out),
            nn.SiLU()
        )

    def forward(self, x):
        # 显式手动填充，确保输出尺寸与输入 x 一致
        # k=3 时，两侧总填充量为 2

        # yw0: 左侧填充 2, 右侧 0 -> 卷积后尺寸与原图一致
        yw0 = self.cw(F.pad(x, (self.k - 1, 0, 0, 0)))
        # yw1: 左侧 0, 右侧填充 2
        yw1 = self.cw(F.pad(x, (0, self.k - 1, 0, 0)))

        # yh0: 上方填充 2, 下方 0
        yh0 = self.ch(F.pad(x, (0, 0, self.k - 1, 0)))
        # yh1: 上方 0, 下方填充 2
        yh1 = self.ch(F.pad(x, (0, 0, 0, self.k - 1)))

        # 检查尺寸并拼接
        # 如果依然有极小概率不匹配（如某些特殊的 stride），可以使用 interpolate 兜底
        out = torch.cat([yw0, yw1, yh0, yh1], dim=1)

        return self.cat_conv(out)
#3. 全局上下文专家 (Global Context Expert)

class ModalityExpertGroup(nn.Module):
    def __init__(self, d_in, d_out, bn, num_modalities=12):
        super().__init__()
        # 为12个模态各准备一个专家（这里采用轻量级的残差结构）
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(d_in, bn, 1),
                nn.GELU(),
                nn.Conv2d(bn, d_out, 1)
            ) for _ in range(num_modalities)
        ])

    def forward(self, x, modal_indices):
        """
        x: (B, C, H, W)
        modal_indices: (B,) 包含 0-11 的整数
        """
        B, C, H, W = x.shape
        out = torch.zeros(B, x.size(1), H, W, device=x.device, dtype=x.dtype)

        # 获取当前 batch 中存在的不同模态索引，减少循环次数
        unique_modals = torch.unique(modal_indices)

        for m_idx_tensor in unique_modals:
            m_idx = int(m_idx_tensor.item())  # 转换为 Python 整数索引
            mask = (modal_indices == m_idx_tensor)

            if mask.any():
                # 只有属于该模态的样本才过该模态的专家
                out[mask] = self.experts[m_idx](x[mask])

        return out

class ContextModify(nn.Module):
    def __init__(self, d_in: int, d_out: int, bn: int, reduction: int = 16) -> None:
        super().__init__()
        self.down = nn.Conv2d(d_in, bn, 1, bias=False)
        hid = max(bn // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(bn * 2, hid, bias=False),
            nn.GELU(),
            nn.Linear(hid, bn, bias=False),
        )
        self.dw = nn.Conv2d(bn, bn, 3, padding=1, groups=bn, bias=False)
        self.norm = nn.BatchNorm2d(bn)
        self.up = nn.Conv2d(bn, d_out, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.down(x)
        gap = z.mean(dim=(2, 3))
        gmp = z.amax(dim=(2, 3))
        w = torch.sigmoid(self.fc(torch.cat([gap, gmp], dim=1))).view(z.shape[0], z.shape[1], 1, 1)
        u = self.norm(self.dw(z * w))
        return self.up(u)
class MoEAdaptMLPBlock(nn.Module):
    def __init__(
        self,
        mlp: MLPBlock,
        expert_num: int,
        embedding_num: int,
        embedding_dim: int,
        adapter_bn: int = 64,
        adapter_act: Type[nn.Module] = nn.GELU,
        adapter_dropout: float = 0.1,
        adapter_scalar: float = 0.1,
    ) -> None:
        super().__init__()
        self.mlp = mlp
        self.expert_num = expert_num

        # --- MoA 状态监控与物理丢弃掩码 ---
        # running_gate_avg: 记录每个专家的滑动平均贡献度
        self.register_buffer('running_gate_avg', torch.ones(expert_num) / expert_num)
        # pruned_mask: 0表示正常，1表示该专家已被物理丢弃
        self.register_buffer('pruned_mask', torch.zeros(expert_num))

        dim = mlp.embedding_dim
        self.adapter_input_embed = nn.Linear(dim, embedding_dim)
        self.adapter_gate = nn.Linear(embedding_dim * embedding_num, expert_num)
        self.adapter_organ_gate = nn.Linear(embedding_dim * 4, 4)

        all_experts = [
            MultiScaleDilatedExpert(dim, dim, adapter_bn),
            PinwheelEdgeExpert(dim, dim, adapter_bn),
            ContextModify(dim, dim, adapter_bn),
        ]
        self.experts = nn.ModuleList(all_experts[:expert_num])
        # 模态专家组：num_modalities 建议设为实际最大值，防止 index out of range
        self.modality_expert_group = ModalityExpertGroup(dim, dim, adapter_bn, num_modalities=12)

        self.adapter_act = adapter_act()
        self.adapter_dropout = adapter_dropout
        if adapter_scalar is None:
            self.adapter_scale = nn.Parameter(torch.ones(1))
        else:
            self.adapter_scale = adapter_scalar

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # 递归初始化所有子模块（卷积、线性层、BN）
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=1e-3)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        # 针对 Gate 部分的特殊初始化（可选，为了让初始选择更平均）
        nn.init.zeros_(self.adapter_gate.weight)
        nn.init.zeros_(self.adapter_gate.bias)

    def forward(self, x: torch.Tensor,
                modal: torch.Tensor, organ: torch.Tensor,modal_indices: torch.Tensor) -> torch.Tensor:
        # x 原始形状: (B, H, W, C) -> (4, 16, 16, 768)
        B, H, W, C = x.shape

        # 1. 转为 NCHW 供卷积专家使用
        x_4d = x.permute(0, 3, 1, 2).contiguous()  # (B, 768, 16, 16)

        adpt_outputs = []
        for i in range(self.expert_num):
            if self.pruned_mask[i] > 0.5:
                # 物理丢弃占位: (B, C, H, W)
                adpt_outputs.append(torch.zeros(B, C, H, W, device=x.device))
            else:
                # 正常计算路径
                e_out = self.experts[i](x_4d)
                e_out = F.dropout(e_out, p=0.1, training=self.training)
                adpt_outputs.append(e_out)

        # 堆叠专家输出: (B, E, C, H, W)
        adpt_stack = torch.stack(adpt_outputs, dim=1)

        # --- Gate 计算 ---
        organ_0, organ_1, organ_2, organ_3, task = organ
        organ_cat = torch.cat([organ_0, organ_1, organ_2, organ_3], dim=-1)
        organ_gate = torch.softmax(self.adapter_organ_gate(organ_cat), dim=-1)
        organ_stack = torch.stack([organ_0, organ_1, organ_2, organ_3], dim=1)
        organ_final = torch.einsum('bec,be->bc', organ_stack, organ_gate)

        # --- 修正点：提取图像特征用于 Gate ---
        # 应该对空间维度 (2, 3) 求平均，得到 (B, 768)
        input_feat = x_4d.mean(dim=(2, 3))
        input_feat = self.adapter_input_embed(input_feat)

        gate_input = torch.cat([organ_final, task, modal, input_feat], dim=-1)
        gate = self.adapter_gate(gate_input)
        if self.pruned_mask.sum() > 0:
            gate = gate.masked_fill(self.pruned_mask.bool(), float('-inf'))
        gate = torch.softmax(gate, dim=1)

        # 更新贡献度
        if self.training:
            current_gate_mean = gate.detach().mean(dim=0)
            self.running_gate_avg.copy_(self.running_gate_avg * 0.9 + current_gate_mean * 0.1)

        modality_fused = self.modality_expert_group(x_4d, modal_indices)
        # --- 修正点：4D 融合 ---
        # adpt_stack: (B, E, C, H, W), gate: (B, E)
        # 使用 einsum 融合得到 (B, C, H, W)
        merged_adpt = torch.einsum('bechw,be->bchw', adpt_stack, gate)

        # 转回 (B, H, W, C) 以匹配原 mlp(x) 的输出
        merged_adpt = (merged_adpt + modality_fused).permute(0, 2, 3, 1).contiguous()#modality_fused

        return self.mlp(x) + merged_adpt * self.adapter_scale, gate
""" 0 1 2 3 不合适
专家靠后训练更快
pos=[4, 5, 10, 11] 0.8536
pos=[5, 6, 10, 11] 0.8540
pos=[6, 8, 10, 11] 0.8576
pos=[5, 7, 10, 11] 0.8535

连续 跳跃 浅深
[0,1,2,3]
[0,2,4,5]
[4, 5, 10, 11] 0.8536
[2,4,8,10]
[6, 7, 8, 9] 0.8529
[6, 8, 9, 11] 0.8558

#%%
pos=[6, 8, 10, 11] 0.8576
pos=[8, 9, 10, 11] 0.8480
pos=[7, 8, 10, 11] 0.8460
pos=[7, 9, 10, 11] 0.8442

[6, 7, 10, 11] 0.8502
[6, 9, 10, 11] 0.8521
[6, 7, 8, 9] 0.8529
[6, 7, 8, 10] 0.8532
[6, 7, 8, 11] 0.8572

[6, 7, 9, 10】0.8514
[6, 7, 9, 11] 0.8644  ！！！！[6, 7, 9, 11]没有裁减 0.8551
[6, 8, 9, 10] 0.8566
[6, 8, 9, 11] 0.8558
[7, 8, 9, 10] 0.8517
[7, 8, 9, 11] 0.8415

[7, 9, 11] 0.8538
[6, 9, 11] 0.8534
[6, 7, 9] 0.8550
[6, 7, 11] 0.8537 ==== 7 ， 9 ，6贡献最大
"""
class MedSegX(nn.Module):
    def __init__(self, sam: Sam, bottleneck_dim: int, embedding_dim: int,
                 expert_num: int,
                 #pos: list = None,
                 #pos = [2,5,8,11],#使用全局的窗口2 5 8 11  太慢了
                 pos = [6,7,9,11], #初始0.8476，改进的expert3 0.8576
                 #pos=[0,2,5]
                 ):
        super(MedSegX, self).__init__()

        assert bottleneck_dim > 0
        assert embedding_dim > 0
        assert expert_num > 0

        # assign Adapter layer position (all layers by default)
        if pos:
            self.pos = pos
        else:
            self.pos = list(range(len(sam.image_encoder.blocks)))

        # freeze SAM image and prompt encoder
        for param in sam.image_encoder.parameters():
            param.requires_grad = False
        for param in sam.prompt_encoder.parameters():
            param.requires_grad = False

        # modality and organ embedding index
        modal_index = get_index(modal_map_idx)
        organ_index_1 = get_index(organ_level_1_map_idx)
        organ_index_2 = get_index(organ_level_2_map_idx)
        organ_index_3 = get_index(organ_level_3_map_idx)

        sam.image_encoder.register_buffer('modal_index', modal_index, False)
        sam.image_encoder.register_buffer('organ_index_1', organ_index_1, False)
        sam.image_encoder.register_buffer('organ_index_2', organ_index_2, False)
        sam.image_encoder.register_buffer('organ_index_3', organ_index_3, False)

        modal_embed = nn.Embedding(len(modal_map_idx), embedding_dim)
        organ_embed_0 = nn.Embedding(1, embedding_dim)
        organ_embed_1 = nn.Embedding(len(organ_level_1_map_idx), embedding_dim)
        organ_embed_2 = nn.Embedding(len(organ_level_2_map_idx), embedding_dim)
        organ_embed_3 = nn.Embedding(len(organ_level_3_map_idx), embedding_dim)
        organ_embed_4 = nn.Embedding(len(task_list)+1, embedding_dim)
        nn.init.zeros_(modal_embed.weight)
        nn.init.zeros_(organ_embed_0.weight)
        nn.init.zeros_(organ_embed_1.weight)
        nn.init.zeros_(organ_embed_2.weight)
        nn.init.zeros_(organ_embed_3.weight)
        nn.init.zeros_(organ_embed_4.weight)

        sam.image_encoder.modal_embed = modal_embed
        sam.image_encoder.organ_embed = nn.ModuleList([
            organ_embed_0, organ_embed_1,
            organ_embed_2, organ_embed_3,
            organ_embed_4,
        ])

        # apply Adapter to SAM image encoder
        for idx, blk in enumerate(sam.image_encoder.blocks):
            if idx not in self.pos:
                continue
            # create moe adapter layers
            blk.mlp = MoEAdaptMLPBlock(
                blk.mlp,
                expert_num=expert_num,
                embedding_num=4,
                embedding_dim=embedding_dim,
                adapter_bn=bottleneck_dim,
            )

        self.sam = sam

    def save_parameters(self) -> dict:
        r"""save both adapter and mask decoder parameters.
        """
        if isinstance(self.sam, torch.nn.DataParallel) or isinstance(self.sam, torch.nn.parallel.DistributedDataParallel):
            state_dict = self.sam.module.state_dict()
        else:
            state_dict = self.sam.state_dict()

        # save adapter parameters
        adapter_tensors = {}
        for key, value in state_dict.items():
            if 'adapter' in key:
                adapter_tensors[key] = value

        # save image encoder parameters
        image_encoder_tensors = {}
        for key, value in state_dict.items():
            if 'modal_embed' in key or 'organ_embed' in key:
                image_encoder_tensors[key] = value

        # save prompt encoder parameters
        prompt_encoder_tensors = {}
        # for key, value in state_dict.items():
        #     if 'prompt_encoder' in key:
        #         prompt_encoder_tensors[key] = value

        # save mask decoder parameters
        mask_decoder_tensors = {}
        for key, value in state_dict.items():
            if 'mask_decoder' in key:
                mask_decoder_tensors[key] = value

        merged_dict = {**adapter_tensors, **image_encoder_tensors, **prompt_encoder_tensors, **mask_decoder_tensors}
        return merged_dict

    def load_parameters(self, state_dict) -> None:
        r"""load both adapter and mask decoder parameters.
        """
        sam_dict = self.sam.state_dict()
        sam_keys = sam_dict.keys()

        # load adapter parameters
        adapter_keys = [k for k in sam_keys if 'adapter' in k]
        adapter_values = [state_dict[k] for k in adapter_keys]
        adapter_new_state_dict = {k: v for k, v in zip(adapter_keys, adapter_values)}
        sam_dict.update(adapter_new_state_dict)

        # load image encoder parameters
        image_encoder_keys = [k for k in sam_keys if 'modal_embed' in k or 'organ_embed' in k]
        image_encoder_values = [state_dict[k] for k in image_encoder_keys]
        image_encoder_new_state_dict = {k: v for k, v in zip(image_encoder_keys, image_encoder_values)}
        sam_dict.update(image_encoder_new_state_dict)

        # load prompt encoder parameters
        # prompt_encoder_keys = [k for k in sam_keys if 'prompt_encoder' in k]
        # prompt_encoder_values = [state_dict[k] for k in prompt_encoder_keys]
        # prompt_encoder_new_state_dict = {k: v for k, v in zip(prompt_encoder_keys, prompt_encoder_values)}
        # sam_dict.update(prompt_encoder_new_state_dict)

        # load mask decoder parameters
        mask_decoder_keys = [k for k in sam_keys if 'mask_decoder' in k]
        mask_decoder_values = [state_dict[k] for k in mask_decoder_keys]
        mask_decoder_new_state_dict = {k: v for k, v in zip(mask_decoder_keys, mask_decoder_values)}
        sam_dict.update(mask_decoder_new_state_dict)

        self.sam.load_state_dict(sam_dict)

    def forward(self, data):
        img, box = data['img'], data['box']
        modal, organ = data['modal'], data['organ']
        if img.shape[1] == 1:
            img = img.repeat(1, 3, 1, 1)  # 在 Batch 后的通道维度重复 3 次

        # modal and organ embedding
        B = img.shape[0]

        modal_index = self.sam.image_encoder.modal_index[modal]
        modal_embed = self.sam.image_encoder.modal_embed(modal_index)
        organ_1, organ_2, organ_3, organ_4 = organ.T
        organ_index_0 = torch.zeros(B, dtype=torch.long, device=img.device)
        organ_embed_0 = self.sam.image_encoder.organ_embed[0](organ_index_0)
        organ_index_1 = self.sam.image_encoder.organ_index_1[organ_1]
        organ_embed_1 = self.sam.image_encoder.organ_embed[1](organ_index_1)
        organ_index_2 = self.sam.image_encoder.organ_index_2[organ_2]
        organ_embed_2 = self.sam.image_encoder.organ_embed[2](organ_index_2)
        organ_index_3 = self.sam.image_encoder.organ_index_3[organ_3]
        organ_embed_3 = self.sam.image_encoder.organ_embed[3](organ_index_3)

        organ_embed_4 = self.sam.image_encoder.organ_embed[4](organ_4)
        organ_embed = (organ_embed_0, organ_embed_1, organ_embed_2, organ_embed_3, organ_embed_4)

        # prompt encoder
        if len(box.shape) == 2:
            box = box[:, None, :]  # (B, 1, 4)

        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
            points=None,
            boxes=box,
            masks=None,
        )

        # adapter image encoder
        input_image = self.sam.preprocess(img) # (B, 3, 256, 256)

        image_embedding, expert_activation = self.sam.image_encoder(input_image, modal_embed, organ_embed,modal_indices=modal) # (B, 256, 16, 16)

        # predicted masks
        mask_predictions, _ = self.sam.mask_decoder(
            image_embeddings=image_embedding, # (B, 256, 64, 64)
            image_pe=self.sam.prompt_encoder.get_dense_pe(), # (B, 256, 64, 64)
            sparse_prompt_embeddings=sparse_embeddings, # (B, 2, 256)
            dense_prompt_embeddings=dense_embeddings, # (B, 256, 64, 64)
            multimask_output=True,
          )

        return mask_predictions
