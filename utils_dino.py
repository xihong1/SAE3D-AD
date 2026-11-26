import os
import sys
from typing import Tuple, Dict
os.environ['DINOV2_DIR'] = r'/mnt/d/lz/others/real3d/dinov2'
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np

def load_dinov2(model_name: str = "dinov2_vitb14", device: str = None) -> torch.nn.Module:

    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # 定位本地 dinov2 仓库根目录
    repo_dir = os.environ.get('DINOV2_DIR')

    # 通过 torch.hub 本地模式加载（需要 hubconf.py）
    model = torch.hub.load(repo_dir, model_name, source='local', pretrained=True)
    model.to(device)
    model.eval()
    return model


def build_preprocess(image_size: int = 336) -> transforms.Compose:
    """DINOv2 使用 336 尺寸（ViT-14 对齐 24x24 tokens）。"""
    return transforms.Compose([
        #transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.Lambda(lambda img: img if img.size==(image_size,image_size) else transforms.Resize((image_size,image_size), interpolation=transforms.InterpolationMode.BICUBIC)(img)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def extract_patch_tokens(model: torch.nn.Module, img: Image.Image, device: str,
                         img_size=336, patch_size=14, layer_idx_list=(2,3,4,5,6,7,8,9,11),fuse="last") -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
    提取 DINOv2 的 patch tokens。适配 dinov2 官方模型的 forward_features 输出。

    Returns:
        tokens: [num_tokens, dim]
        (H, W): token 网格大小（如 37x37）
    """
    preprocess = build_preprocess(336)
    x = preprocess(img).unsqueeze(0).to(device)

    # dinov2 官方模型 forward_features 一般返回 dict，包含 x_norm_patchtokens
    # out = model.forward_features(x)
    # if isinstance(out, dict) and 'x_norm_patchtokens' in out:
    #     tokens = out['x_norm_patchtokens']  # [B, HW, C]
    # elif isinstance(out, (list, tuple)):
    #     tokens = out[-1]
    # else:
    #     # 兜底：去掉 cls token，保留剩余 tokens
    #     if out.dim() == 3 and out.shape[1] > 1:
    #         tokens = out[:, 1:, :]
    #     else:
    #         raise RuntimeError('无法从模型输出解析 patch tokens')
    """
    从 DINOv2 模型中提取多层patch tokens。
    """
    layer_idx_list = sorted(list(layer_idx_list))
    num_layers = len(layer_idx_list)    
    inter = model.get_intermediate_layers(
                x,
                n=layer_idx_list,
                return_class_token=False,
                reshape=False,
                norm=True,
            )
        
    # ---------------------- 新增：打印特征维度信息 ----------------------
    # print("=== 特征维度信息 ===")
    # print(f"原始 tokens 形状 (B, HW, C): {tokens.shape}")  # 批量数、token总数、特征维度
    # print(f"特征维度（每个token的维度）: {tokens.shape[-1]}")  # 关键：获取C（特征维度）
    # print(f"Token 总数: {tokens.shape[1]}")  # HW（token总数）
    # -------------------------------------------------------------------
    print(inter[0].shape)
    if fuse == "last":
        # 取最后一层的特征
        tokens = inter[-1][0]  # [B, HW, C]
    elif fuse == "cat":
        # 拼接多层特征
        tokens = torch.cat(inter,dim=-1)[0]  # [B, HW, C_total]
    elif fuse == "max":
        tokens = torch.stack(inter,dim=0).max(dim=0)[0] # [B, HW, C]
    else:
        # 平均融合多层特征
        tokens = torch.stack(inter,dim=0).mean(dim=0)[0] # [B, HW, C]
    hw = tokens.shape[0]
    H = W = img_size // patch_size
    assert H * W == hw, f"token 数 {hw} 与 {H}x{W} 不匹配，检查分辨率是否为 {patch_size} 的倍数"
    return tokens, (H, W)

def downsample_mask_to_tokens(mask_np: np.ndarray, token_hw: Tuple[int, int]) -> np.ndarray:
    """
    将 HxW 二值掩码下采样到 token 网格大小（平均池化后阈值化）。
    Args:
        mask_np: (H_img, W_img) in {0,1}
        token_hw: (H_tok, W_tok)
    Returns:
        token_mask: (H_tok, W_tok) in {0,1}
    """
    Ht, Wt = token_hw
    mask_t = torch.from_numpy(mask_np.astype(np.float32))[None, None, ...]
    mask_t = F.interpolate(mask_t, size=(Ht, Wt), mode='area')
    token_mask = (mask_t[0, 0].numpy() >= 0.2).astype(np.uint8)#0.2 → patch 中 20% 以上是前景就算 token 是前景
    return token_mask


def apply_token_mask(tokens: torch.Tensor, token_mask: np.ndarray) -> torch.Tensor:
    """根据 token_mask 过滤前景 tokens。"""
    HtWt = token_mask.reshape(-1)
    keep_idx = np.where(HtWt > 0)[0]
    if keep_idx.size == 0:
        return tokens.new_zeros((0, tokens.shape[-1]))
    return tokens[keep_idx]


