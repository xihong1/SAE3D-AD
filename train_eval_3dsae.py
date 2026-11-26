import os
import glob
import json
import copy
import argparse
import csv

import numpy as np
import cv2
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.colors
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.neighbors import NearestNeighbors

from sae import BatchTopKSAE
from utils_dino import load_dinov2, extract_patch_tokens, downsample_mask_to_tokens, apply_token_mask


# ============================================================================
# Part 1: 训练相关（来自 train_sae.py）
# ============================================================================

class TokenDataset(torch.utils.data.Dataset):
    def __init__(self, tokens):
        self.tokens = tokens

    def __len__(self):
        return self.tokens.shape[0]

    def __getitem__(self, idx):
        return self.tokens[idx]


def iter_render_images(root_dir, class_filter, shot=None):
    """
    遍历渲染图。兼容结构: class/train/good/2d_masks 与 class/train/good/2d_rendering。
    优先使用 2d_masks/<sample>/view_*_masked.png；若不存在则回退到 2d_rendering + *_mask.png。

    shot: 每类用于训练的最大样本数（None 表示全部样本，即 all-shot）。
    """
    class_filter = set(class_filter)

    for class_name in sorted(os.listdir(root_dir)):
        class_root = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_root):
            continue
        if class_name not in class_filter:
            continue

        candidate_good_dirs = [os.path.join(class_root, 'train', 'good')]
        for good_dir in candidate_good_dirs:
            if not os.path.isdir(good_dir):
                continue
            rendering_dir = os.path.join(good_dir, '2d_rendering')
            masks_dir = os.path.join(good_dir, '2d_masks')
            # if not os.path.isdir(masks_dir):#change masks_dir to rendering_dir
            if not os.path.isdir(rendering_dir):
                continue

            all_samples = [s for s in sorted(os.listdir(rendering_dir)) if os.path.isdir(os.path.join(rendering_dir, s))]#change masks_dir to rendering_dir
            if len(all_samples) == 0:
                continue

            selected_samples = all_samples if shot is None else all_samples[:shot]

            # for sample in selected_samples:
            #     sample_mask_dir = os.path.join(masks_dir, sample)

            #     masked_list = sorted(glob.glob(os.path.join(sample_mask_dir, 'view_*_masked.png')))
            #     if masked_list:
            #         for masked_path in masked_list:
            #             yield class_name, sample, masked_path, None
            #     else:
            #         print(f"类别 {class_name} 样本 {sample} 没有 masked 图，回退到 rendering + *_mask.png")
            #         if not os.path.isdir(rendering_dir):
            #             continue
            #         img_dir = os.path.join(rendering_dir, sample)
            #         if not os.path.isdir(img_dir):
            #             continue
            #         for img_path in sorted(glob.glob(os.path.join(img_dir, 'view_*.png'))):
            #             base = os.path.splitext(os.path.basename(img_path))[0]
            #             mask_path = os.path.join(sample_mask_dir, f"{base}_mask.png")
            #             if os.path.exists(mask_path):
            #                 yield class_name, sample, img_path, mask_path
            for sample in selected_samples:
                            if rendering_dir:
                                if not os.path.isdir(rendering_dir):
                                    continue
                                img_dir = os.path.join(rendering_dir, sample)
                                if not os.path.isdir(img_dir):
                                    continue
                                for img_path in sorted(glob.glob(os.path.join(img_dir, 'view_*.png'))):
                                    # base = os.path.splitext(os.path.basename(img_path))[0]
                                    # mask_path = os.path.join(masks_dir, sample, f"{base}_mask.png")
                                    # if os.path.exists(mask_path):
                                    yield class_name, sample, img_path, None
                            # sample_mask_dir = os.path.join(masks_dir, sample)
                            # else:
                            #     print(f"类别 {class_name} 样本 {sample} 没有 masked 图，回退到 rendering + *_mask.png")
                            #     if not os.path.isdir(rendering_dir):
                            #         continue
                            #     img_dir = os.path.join(rendering_dir, sample)
                            #     if not os.path.isdir(img_dir):
                            #         continue
                            #     for img_path in sorted(glob.glob(os.path.join(img_dir, 'view_*.png'))):
                            #         base = os.path.splitext(os.path.basename(img_path))[0]
                            #         mask_path = os.path.join(sample_mask_dir, f"{base}_mask.png")
                            #         if os.path.exists(mask_path):
                            #             yield class_name, sample, img_path, mask_path


def collect_training_tokens(root_dir, class_name, model_name='dinov2_vitg14_reg',
                            min_tokens=1, device=None, cfg=None, shot=None):
    """
    收集训练样本的正常 token。
    Returns:
        all_tokens: (N, D) 所有前景 token 的特征
    """
    model = load_dinov2(model_name=model_name, device=device)
    model.eval()

    all_tokens = []

    desc = f'收集 {class_name} 的训练 token'
    if shot is not None:
        desc += f' ({shot}-shot)'

    for cls, sample, img_path, mask_path in tqdm(
        list(iter_render_images(root_dir, class_filter={class_name}, shot=shot)),
        desc=desc
    ):
        try:
            img = Image.open(img_path)
            if mask_path is None:
                gray = np.array(img.convert('L'))
                mask_np = (gray > 0).astype(np.uint8)
            else:
                mask = Image.open(mask_path).convert('L')
                mask_np = (np.array(mask) > 0).astype(np.uint8)

            layer_idx_list = cfg.layer_idx_list
            fuse = cfg.fuse
            image_size = cfg.image_size
            patch_size = cfg.patch_size

            with torch.no_grad():
                tokens, (Ht, Wt) = extract_patch_tokens(
                    model, img, device,
                    layer_idx_list=layer_idx_list, fuse=fuse,
                    img_size=image_size, patch_size=patch_size,
                )

            token_mask = downsample_mask_to_tokens(mask_np, (Ht, Wt))
            fg_tokens = apply_token_mask(tokens, token_mask)

            if fg_tokens.shape[0] < min_tokens:
                continue

            all_tokens.append(fg_tokens.cpu().numpy())
            print(f"✓ {sample} {os.path.basename(img_path)}: {fg_tokens.shape[0]} tokens")

        except Exception as e:
            print(f"✗ 处理 {sample} 出错: {e}")
            continue

    if len(all_tokens) == 0:
        raise RuntimeError(f'类别 {class_name} 未收集到任何前景 token')

    all_tokens = np.concatenate(all_tokens, axis=0)
    print(f"\n✓ 总共收集 {all_tokens.shape[0]} 个正常 token，维度：{all_tokens.shape[1]}")

    return all_tokens


def train_sae(tokens, class_name, cfg, output_dir='./sae_models'):
    """训练 BatchTopKSAE 模型"""
    cfg = cfg.copy()

    os.makedirs(output_dir, exist_ok=True)

    writer = SummaryWriter(os.path.join(output_dir, 'logs'))

    print(f"\n[SAE 配置]")
    for key in ['act_size', 'dict_size', 'top_k', 'top_k_aux', 'l1_coeff', 'aux_penalty', 'n_batches_to_dead']:
        print(f"  {key}: {cfg[key]}")

    print(f"\n[训练参数]")
    print(f"  轮数: {cfg['num_epochs']}")
    print(f"  Batch 大小: {cfg['batch_size']}")
    print(f"  设备: {cfg['device']}")

    dataset = TokenDataset(tokens)
    dataloader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True, drop_last=False, num_workers=0)

    print(f"\n[数据加载器] Token 数: {len(dataset)}, Batch 数: {len(dataloader)}")

    sae_model = BatchTopKSAE(cfg)
    optimizer = torch.optim.Adam(sae_model.parameters(), lr=cfg['learning_rate'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['num_epochs'])

    print(f"\n[开始训练] 总轮数: {cfg['num_epochs']}\n" + "=" * 120)

    sae_model.train()
    best_loss = float('inf')
    loss_history = []
    global_step = 0

    last_epoch_min_activations = []

    for epoch in range(cfg['num_epochs']):
        epoch_losses = {'total': 0.0, 'l2': 0.0, 'l1': 0.0, 'aux': 0.0, 'l0_norm': 0.0}
        num_dead_features_epoch = []

        with tqdm(dataloader, desc=f'Epoch {epoch+1:3d}/{cfg["num_epochs"]}',
                  bar_format='{l_bar}{bar:25}{r_bar}') as pbar:
            for batch_tokens in pbar:
                batch_tokens = batch_tokens.to(cfg['device'])

                output = sae_model(batch_tokens)
                loss = output['loss']

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sae_model.parameters(), max_norm=10)
                optimizer.step()

                epoch_losses['total'] += output['loss'].item()
                epoch_losses['l2'] += output['l2_loss'].item()
                epoch_losses['l1'] += output['l1_loss'].item()
                epoch_losses['l0_norm'] += output['l0_norm'].item()
                epoch_losses['aux'] += output['aux_loss'].item()

                num_dead_features_epoch.append(output['num_dead_features'].item())

                if epoch == cfg['num_epochs'] - 1:
                    non_zero_acts = output['feature_acts'][output['feature_acts'] != 0]
                    min_activation = non_zero_acts.abs().min().item() if non_zero_acts.numel() > 0 else 0
                    last_epoch_min_activations.append(min_activation)

                writer.add_scalar('Loss/batch', loss.item(), global_step)
                writer.add_scalar('L2_Loss/batch', output['l2_loss'].item(), global_step)
                writer.add_scalar('L1_Loss/batch', output['l1_loss'].item(), global_step)
                writer.add_scalar('L0_Norm/batch', output['l0_norm'].item(), global_step)
                writer.add_scalar('Aux_Loss/batch', output['aux_loss'].item(), global_step)
                writer.add_scalar('Dead_Features/batch', output['num_dead_features'].item(), global_step)

                global_step += 1

                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'l2': f'{output["l2_loss"].item():.4f}',
                    'dead': int(output['num_dead_features'].item())
                })

        num_batches = len(dataloader)
        avg_losses = {k: v / num_batches for k, v in epoch_losses.items()}
        loss_history.append(avg_losses['total'])

        scheduler.step()

        writer.add_scalar('Loss/epoch', avg_losses['total'], epoch + 1)
        writer.add_scalar('L2_Loss/epoch', avg_losses['l2'], epoch + 1)
        writer.add_scalar('L1_Loss/epoch', avg_losses['l1'], epoch + 1)
        writer.add_scalar('Aux_Loss/epoch', avg_losses['aux'], epoch + 1)
        writer.add_scalar('L0_Norm/epoch', avg_losses['l0_norm'], epoch + 1)
        writer.add_scalar('Dead_Features/epoch', np.mean(num_dead_features_epoch), epoch + 1)
        writer.add_scalar('Learning_Rate/epoch', optimizer.param_groups[0]['lr'], epoch + 1)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{cfg['num_epochs']} | "
                  f"Loss: {avg_losses['total']:.6f} | L2: {avg_losses['l2']:.6f} | "
                  f"L0: {avg_losses['l0_norm']:.2f} | Dead: {np.mean(num_dead_features_epoch):.1f} | "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e}")

        if avg_losses['total'] < best_loss:
            best_loss = avg_losses['total']
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': sae_model.state_dict(),
                'loss': best_loss,
                'cfg': cfg
            }, os.path.join(output_dir, 'sae_model_best.pt'))

    print("=" * 120)

    torch.save({
        'epoch': cfg['num_epochs'],
        'model_state_dict': sae_model.state_dict(),
        'loss': avg_losses['total'],
        'cfg': cfg
    }, os.path.join(output_dir, 'sae_model_final.pt'))

    global_threshold = np.mean(last_epoch_min_activations)
    print(f"\n[训练完成] 全局通用阈值 θ: {global_threshold:.6f}")

    threshold_path = os.path.join(output_dir, 'global_threshold.json')
    with open(threshold_path, 'w') as f:
        json.dump({'global_threshold': global_threshold}, f)

    print(f"\n[训练完成]")
    print(f"  最优损失: {best_loss:.6f}, 最终损失: {avg_losses['total']:.6f}")

    writer.close()

    return sae_model, cfg, loss_history


def generate_output_dir(base_dir, class_name, cfg):
    """根据参数动态生成输出目录"""
    folder_name = f"bs{cfg['batch_size']}_dict{cfg['dict_size']}_topk{cfg['top_k']}_epochs{cfg['num_epochs']}"
    return os.path.join(base_dir, class_name, folder_name)


# ============================================================================
# Part 2: 评估相关（来自 eval.py）
# ============================================================================

class AnomalyAnalyzer:
    def __init__(self, data_dir, sae_model_path, threshold_path, model_name='dinov2_vitb14',
                 target_classes=None, device=None,
                 layer_idx_list=(2, 3, 4, 5, 6, 7, 8, 9), fuse='mean',
                 image_size=336, patch_size=14,
                 orig_base='/mnt/d/lz/data/Real3D-AD-PCD_ransac'):
        self.data_dir = data_dir
        self.model_name = model_name
        self.target_classes = target_classes
        self.sae_model_path = sae_model_path
        self.threshold_path = threshold_path
        self.layer_idx_list = layer_idx_list
        self.fuse = fuse
        self.image_size = image_size
        self.patch_size = patch_size
        self.orig_base = orig_base

        if device is None:
            self.device = torch.device('cuda:3')
        else:
            self.device = torch.device(device)
            print(f"使用设备: {self.device}")

        print("加载DINOv2模型...")
        self.model = load_dinov2(model_name, device=self.device).to(self.device)
        self.model.eval()

        print("加载 SAE 模型...")
        self.sae_model = self.load_sae_model()

        print("加载全局通用阈值...")
        self.global_threshold = self.load_global_threshold()

    def load_sae_model(self):
        checkpoint = torch.load(self.sae_model_path, map_location=self.device)

        state_dict = checkpoint['model_state_dict']

        if "num_batches_not_active" in state_dict:
            print("Removing unexpected key: num_batches_not_active")
            del state_dict["num_batches_not_active"]

        cfg = checkpoint['cfg']
        cfg["device"] = str(self.device)
        sae_model = BatchTopKSAE(cfg)
        sae_model.load_state_dict(checkpoint['model_state_dict'])
        sae_model.to(self.device)
        sae_model.eval()
        return sae_model

    def load_global_threshold(self):
        with open(self.threshold_path, 'r') as f:
            data = json.load(f)
        return data['global_threshold']

    def extract_view_features(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"无法读取图像: {img_path}")

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)

        device = self.device
        patch_tokens, (H, W) = extract_patch_tokens(
            self.model, img_pil, device,
            img_size=self.image_size, patch_size=self.patch_size,
            layer_idx_list=self.layer_idx_list, fuse=self.fuse,
        )

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask2d = (gray > 0).astype(np.uint8)

        mask_tokens = downsample_mask_to_tokens(mask2d, (H, W))
        if torch.is_tensor(mask_tokens):
            mask_tokens = mask_tokens.detach().cpu().numpy()
        keep_idx = np.where(mask_tokens.reshape(-1) > 0)[0]
        foreground_features = patch_tokens[keep_idx]

        if len(foreground_features) == 0:
            raise RuntimeError(f"未找到前景特征: {img_path}")

        return foreground_features.detach().cpu().numpy(), mask2d, (H, W), keep_idx

    def compute_anomaly_score(self, sample_path):
        view_scores = []
        anomaly_maps = []
        view_ids = []

        for view_id in range(9):
            mask_img_path = os.path.join(sample_path, f"view_{view_id}.png")
            if not os.path.exists(mask_img_path):
                print(f"掩码图片不存在: {mask_img_path}")
                continue

            try:
                features, mask2d, grid, keep_idx = self.extract_view_features(mask_img_path)
                features = torch.from_numpy(features).to(self.device)

                with torch.no_grad():
                    output = self.sae_model(features, use_threshold=True, threshold=self.global_threshold)
                    reconstructed = output['sae_out']

                cos_sim = torch.nn.functional.cosine_similarity(features, reconstructed, dim=1)
                s_patch = (1 - cos_sim)
                s_patch_np = s_patch.cpu().numpy()

                Ht, Wt = grid
                token_scores_full = np.zeros(Ht * Wt, dtype=np.float32)
                token_scores_full[keep_idx] = s_patch_np
                token_map = token_scores_full.reshape(Ht, Wt)

                anomaly_map = cv2.resize(token_map, (mask2d.shape[1], mask2d.shape[0]), interpolation=cv2.INTER_CUBIC)
                anomaly_map = anomaly_map * (mask2d > 0)

                top_k = max(1, int(len(s_patch) * 0.01))
                top_distances = np.partition(s_patch.cpu().numpy(), -top_k)[-top_k:]
                view_score = np.mean(top_distances)

                view_scores.append(view_score)
                anomaly_maps.append(anomaly_map)
                view_ids.append(view_id)

            except Exception as e:
                print(f"处理视角 {view_id} 时出错: {e}")
                continue

        sample_score = max(view_scores) if view_scores else 0.0

        return sample_score, view_scores, anomaly_maps, view_ids

    def plot_score_distribution(self, scores, labels, save_path):
        normal_scores = [s for s, l in zip(scores, labels) if l == 0]
        anomaly_scores = [s for s, l in zip(scores, labels) if l == 1]

        normal_min = min(normal_scores) if normal_scores else None
        normal_max = max(normal_scores) if normal_scores else None
        anomaly_min = min(anomaly_scores) if anomaly_scores else None
        anomaly_max = max(anomaly_scores) if anomaly_scores else None

        plt.figure(figsize=(10, 6))
        plt.hist(normal_scores, bins=50, alpha=0.7, label='normal sample', density=True, color='blue')
        plt.hist(anomaly_scores, bins=50, alpha=0.7, label='abnormal sample', density=True, color='red')

        annotate_text = []
        if normal_min is not None:
            annotate_text.append(f'normal sample min: {normal_min:.4f}, max: {normal_max:.4f}')
        if anomaly_min is not None:
            annotate_text.append(f'abnormal sample min: {anomaly_min:.4f}, max: {anomaly_max:.4f}')
        if annotate_text:
            plt.annotate(
                '\n'.join(annotate_text),
                xy=(0.95, 0.95),
                xycoords='axes fraction',
                ha='right', va='top',
                bbox=dict(facecolor='white', alpha=0.8)
            )

        plt.xlabel('anomlay score')
        plt.ylabel('density')
        plt.title('anomlay score distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"分数分布图保存到: {save_path}")

    def visualize_sample_anomaly_maps(self, sample_path, save_path=None):
        sample_name = os.path.basename(sample_path)

        try:
            sample_score, view_scores, anomaly_maps, view_ids = self.compute_anomaly_score(sample_path)
        except Exception as e:
            print(f"计算样本 {sample_name} 异常分数时出错: {e}")
            return

        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        axes = axes.flatten()

        if len(anomaly_maps) > 0:
            if len(view_scores) == len(anomaly_maps):
                max_idx = int(np.argmax(view_scores))
            else:
                max_idx = 0
            vmax = float(np.nanmax(anomaly_maps[max_idx])) if np.size(anomaly_maps[max_idx]) > 0 else 1.0
            vmin = 0.0
        else:
            vmin, vmax = 0.0, 1.0
        norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

        for i in range(9):
            ax = axes[i]
            ax.axis('off')

            if i < len(view_ids):
                view_id = view_ids[i]

                masked_path = os.path.join(sample_path, f"view_{view_id}_masked.png")
                img_path_to_show = None
                if os.path.exists(masked_path):
                    img_path_to_show = masked_path
                else:
                    masks_dir = os.path.dirname(sample_path)
                    split_dir = os.path.dirname(masks_dir)
                    sample_name = os.path.basename(sample_path)
                    fallback_path = os.path.join(split_dir, '2d_rendering', sample_name, f"view_{view_id}.png")
                    if os.path.exists(fallback_path):
                        img_path_to_show = fallback_path

                if img_path_to_show and os.path.exists(img_path_to_show):
                    img = cv2.imread(img_path_to_show)
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax.imshow(img_rgb, alpha=0.7)
                    if i < len(anomaly_maps):
                        ax.imshow(anomaly_maps[i], cmap='jet', alpha=0.5, norm=norm)
                    ax.set_title(f'View {view_id} (Score: {view_scores[i]:.4f})', fontsize=10)
                else:
                    ax.text(0.5, 0.5, f'View {view_id}\n未找到图像',
                            ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f'View {view_id} (Score: {view_scores[i]:.4f})', fontsize=10)
            else:
                ax.text(0.5, 0.5, '无数据', ha='center', va='center', transform=ax.transAxes)

        plt.suptitle(f'Sample: {sample_name} | Score: {sample_score:.4f}', fontsize=14)
        plt.tight_layout(rect=[0.0, 0.0, 0.92, 0.96])
        cbar_ax = fig.add_axes([0.935, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='jet'), cax=cbar_ax)
        cbar.set_label('Anomaly Score')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"样本异常图保存到: {save_path}")

        plt.close()

    def multiview_to_point_scores(self, sample_masks_dir, view_ids, anomaly_maps, fill_value=0.0, agg='max'):
        masks_dir = os.path.dirname(sample_masks_dir)
        split_dir = os.path.dirname(masks_dir)
        sample_name = os.path.basename(sample_masks_dir)
        cor_dir = os.path.join(split_dir, '2d_3d_cor', sample_name)

        first_cor = np.load(os.path.join(cor_dir, f"view_{view_ids[0]}_cor.npy"))
        N = first_cor.shape[0]

        if agg == 'max':
            point_scores = np.full(N, -np.inf, dtype=np.float32)
        else:
            point_scores = np.zeros(N, dtype=np.float32)

        visible_counts = np.zeros(N, dtype=np.int32)

        for local_idx, view_id in enumerate(view_ids):
            cor_path = os.path.join(cor_dir, f"view_{view_id}_cor.npy")
            if not os.path.exists(cor_path):
                continue
            cor = np.load(cor_path)
            uv = cor[:, :2].astype(int)
            vis = cor[:, 2].astype(np.uint8)

            amap = anomaly_maps[local_idx]
            H, W = amap.shape[:2]

            u = np.clip(uv[:, 0], 0, W - 1)
            v = np.clip(uv[:, 1], 0, H - 1)

            idx_vis = np.where(vis > 0)[0]
            vals = amap[v[idx_vis], u[idx_vis]].astype(np.float32)

            if agg == 'max':
                point_scores[idx_vis] = np.maximum(point_scores[idx_vis], vals)
            elif agg == 'mean':
                point_scores[idx_vis] += vals
            else:
                raise ValueError("agg must be 'max' or 'mean'")

            visible_counts[idx_vis] += 1

        if agg == 'mean':
            nonzero = visible_counts > 0
            point_scores[nonzero] = point_scores[nonzero] / visible_counts[nonzero]
            point_scores[~nonzero] = fill_value

        if agg == 'max':
            point_scores[visible_counts == 0] = fill_value

        return point_scores, visible_counts

    @staticmethod
    def propagate_scores_to_full_points(orig_points_or_path, rendered_pcd_path, rendered_scores, k=3):
        if isinstance(orig_points_or_path, (str, os.PathLike)):
            orig_pc = o3d.io.read_point_cloud(orig_points_or_path)
        else:
            X_full = np.asarray(orig_points_or_path, dtype=np.float32)
            if X_full.ndim != 2 or X_full.shape[1] != 3:
                raise ValueError(f"orig_points_or_path 需要形状 (N,3)，实际为 {X_full.shape}")
            orig_pc = o3d.geometry.PointCloud()
            orig_pc.points = o3d.utility.Vector3dVector(X_full)

        rend_pc = o3d.io.read_point_cloud(rendered_pcd_path)
        X_rend = np.asarray(rend_pc.points).astype(np.float32)

        orig_pc_rot = copy.deepcopy(orig_pc)
        X_full_rot = np.asarray(orig_pc_rot.points).astype(np.float32)

        nn = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(X_rend.astype(np.float32))
        dists, idxs = nn.kneighbors(X_full_rot)

        full_scores = []
        for idx in idxs:
            neighbor_scores = rendered_scores[idx]
            valid_idx = np.where(neighbor_scores > 0)[0]
            if len(valid_idx) > 0:
                top_k_valid = valid_idx[:min(k, len(valid_idx))]
                avg_score = neighbor_scores[top_k_valid].mean()
            else:
                avg_score = 0.0
            full_scores.append(avg_score)

        full_scores = np.array(full_scores, dtype=np.float32)
        return full_scores

    @staticmethod
    def save_point_score_txt(xyz, scores, save_path):
        """将全点云坐标与异常分数保存为 txt 可视化文件。

        参考 MVR_real3d.py：把分数归一化后经 JET colormap 上色，与点云坐标 (x,y,z)
        拼接，输出 6 列：x y z r g b（r/g/b 为 0-255 整数，可直接在 CloudCompare 等工具中查看）。
        """
        xyz = np.asarray(xyz, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"xyz 需要形状 (N,3)，实际为 {xyz.shape}")
        if scores.ndim != 1 or scores.shape[0] != xyz.shape[0]:
            raise ValueError(f"scores 需要形状 (N,)，实际为 {scores.shape}")

        s_min = float(scores.min())
        s_max = float(scores.max())
        if s_max - s_min > 1e-12:
            norm_scores = (scores - s_min) / (s_max - s_min)
        else:
            norm_scores = np.zeros_like(scores)

        color_u8 = (norm_scores * 255).astype(np.uint8).reshape(-1, 1)
        rgb = cv2.applyColorMap(color_u8, cv2.COLORMAP_JET)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).reshape(-1, 3)

        out = np.concatenate([xyz, rgb.astype(np.float32)], axis=1)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savetxt(save_path, out, fmt='%.6f %.6f %.6f %.0f %.0f %.0f')
        print(f"  保存异常分数点云: {save_path} (N={xyz.shape[0]})")

    def evaluate_3d_point_and_object(self, output_dir=None, agg='mean', top_ratio=0.01, class_name=None, visualize_2d=False, visualize_3d=False):
        if self.target_classes is None:
            class_names = sorted([d for d in os.listdir(self.data_dir) if os.path.isdir(os.path.join(self.data_dir, d))])
        else:
            class_names = self.target_classes

        all_class_results = {}

        for current_class in class_names:
            class_dir = os.path.join(self.data_dir, current_class)
            if not os.path.isdir(class_dir):
                continue
            print(f"\n[3D评估 类别] {current_class}")

            if visualize_2d and output_dir:
                vis_2d_dir = os.path.join(output_dir, current_class, '2d_visualization')
                os.makedirs(vis_2d_dir, exist_ok=True)
                print(f"  2D可视化输出目录: {vis_2d_dir}")

            class_point_scores = []
            class_point_labels = []
            class_obj_scores = []
            class_obj_labels = []

            for split in ['test/good/2d_rendering', 'test/anomaly/2d_rendering']:
                split_dir = os.path.join(class_dir, split)
                if not os.path.isdir(split_dir):
                    continue

                is_anomaly = int('anomaly' in split)
                samples = sorted(os.listdir(split_dir))
                for sample in tqdm(samples, desc=f"  处理 {split}"):
                    sample_dir = os.path.join(split_dir, sample)
                    if not os.path.isdir(sample_dir):
                        continue

                    try:
                        sample_score_2d, view_scores, anomaly_maps, view_ids = self.compute_anomaly_score(sample_dir)
                    except Exception as e:
                        print(f"    跳过 {sample}：compute_anomaly_score 出错: {e}")
                        continue

                    if len(anomaly_maps) == 0:
                        print(f"    跳过 {sample}：找不到 anomaly_maps")
                        continue

                    if visualize_2d and output_dir:
                        if 'good' in split:
                            sub_dir = os.path.join(vis_2d_dir, 'good')
                        else:
                            sub_dir = os.path.join(vis_2d_dir, 'anomaly')
                        os.makedirs(sub_dir, exist_ok=True)
                        vis_filename = f"{sample}.png"
                        vis_path = os.path.join(sub_dir, vis_filename)
                        self.visualize_sample_anomaly_maps(sample_dir, vis_path)

                    point_scores, visible_counts = self.multiview_to_point_scores(sample_dir, view_ids, anomaly_maps, agg=agg)

                    split_root = os.path.dirname(sample_dir)
                    split_root = os.path.dirname(split_root)
                    pcd_path_rend = os.path.join(split_root, 'pcd', f'{sample}.pcd')
                    if not os.path.exists(pcd_path_rend):
                        print(f"    警告: 缺少渲染下采样点云: {pcd_path_rend}，跳过 {sample}")
                        continue

                    orig_base = self.orig_base
                    orig_pcd_path = os.path.join(orig_base, current_class, "test", f"{sample}.pcd")
                    # GT 目录大小写兼容: Real3D-AD 用小写 "gt", Anomaly-ShapeNet-v2 用大写 "GT"
                    gt_dir = "gt" if os.path.isdir(os.path.join(orig_base, current_class, "gt")) else "GT"
                    orig_gt_txt = os.path.join(orig_base, current_class, gt_dir, f"{sample}.txt")

                    if is_anomaly:
                        if not os.path.exists(orig_gt_txt):
                            print(f"    警告: 异常样本缺少 GT: {orig_gt_txt}，跳过 {sample}")
                            continue
                        # GT 分隔符自动判断: Real3D-AD 用空白, Anomaly-ShapeNet-v2 用逗号
                        with open(orig_gt_txt) as _f:
                            _first = _f.readline().strip()
                        gt_delimiter = ',' if ',' in _first else None
                        gt_arr = np.genfromtxt(orig_gt_txt, dtype=np.float32, ndmin=2, delimiter=gt_delimiter)
                        if gt_arr.ndim != 2 or gt_arr.shape[1] < 4:
                            print(f"    警告: GT 格式错误(需>=4列): {orig_gt_txt}，跳过 {sample}")
                            continue
                        points_o = gt_arr[:, :3]
                        gt_vals = gt_arr[:, 3]

                        full_point_scores = AnomalyAnalyzer.propagate_scores_to_full_points(
                            orig_points_or_path=points_o,
                            rendered_pcd_path=pcd_path_rend,
                            rendered_scores=point_scores.astype(np.float32),
                            k=3
                        )
                        full_point_labels = (gt_vals > 0).astype(np.int32)
                        N = len(full_point_scores)
                        full_points_xyz = points_o
                    else:
                        full_point_scores = AnomalyAnalyzer.propagate_scores_to_full_points(
                            orig_points_or_path=orig_pcd_path,
                            rendered_pcd_path=pcd_path_rend,
                            rendered_scores=point_scores.astype(np.float32),
                            k=3
                        )
                        N = len(full_point_scores)
                        full_point_labels = np.zeros(N, dtype=np.int32)
                        full_points_xyz = np.asarray(o3d.io.read_point_cloud(orig_pcd_path).points, dtype=np.float32)

                    if visualize_3d and output_dir:
                        vis_3d_dir = os.path.join(output_dir, current_class, '3d_visualization')
                        sub_dir = os.path.join(vis_3d_dir, 'good' if 'good' in split else 'anomaly')
                        os.makedirs(sub_dir, exist_ok=True)
                        vis_path = os.path.join(sub_dir, f"{sample}.txt")
                        AnomalyAnalyzer.save_point_score_txt(full_points_xyz, full_point_scores, vis_path)

                    class_point_scores.append(full_point_scores.astype(np.float32))
                    class_point_labels.append(full_point_labels)

                    k_all = max(1, int(N * float(top_ratio)))
                    topk_vals_all = np.partition(full_point_scores, -k_all)[-k_all:]
                    obj_score = float(np.mean(topk_vals_all))
                    # if self.data_dir.basename.startswith("Real3D-AD"):
                        # topk_vals_all=full_point_scores
                        # obj_score = float(np.mean(topk_vals_all))
                        # print(f"  {current_class}/{sample}: Real3D-AD 异常样本，使用所有点的最大分数作为对象分数")
                    class_obj_scores.append(float(np.mean(topk_vals_all)))#change
                    # class_obj_scores.append(obj_score)
                    class_obj_labels.append(is_anomaly)

            if len(class_point_scores) == 0:
                print(f"  {current_class}: 没有收集到任何 3D 点级数据，跳过")
                continue

            pts_scores = np.concatenate(class_point_scores, axis=0)
            pts_labels = np.concatenate(class_point_labels, axis=0)

            point_auroc = roc_auc_score(pts_labels, pts_scores)
            point_aupr = average_precision_score(pts_labels, pts_scores)

            obj_scores = np.asarray(class_obj_scores, dtype=np.float32)
            obj_labels = np.asarray(class_obj_labels, dtype=np.int32)

            obj_auroc = roc_auc_score(obj_labels, obj_scores)
            obj_aupr = average_precision_score(obj_labels, obj_scores)

            print(f"  {current_class}: point AUROC={point_auroc:.4f}, point AUPR={point_aupr:.4f}, "
                  f"object AUROC={obj_auroc:.4f}, object AUPR={obj_aupr:.4f}")

            class_results = {
                "class_name": current_class,
                "class": current_class,
                "point_auroc": float(point_auroc),
                "point_aupr": float(point_aupr),
                "object_auroc": float(obj_auroc),
                "object_aupr": float(obj_aupr),
                "aggregation_method": agg,
                "top_ratio": top_ratio,
                "total_points": int(len(pts_scores)),
                "total_objects": int(len(obj_scores)),
                "normal_points": int(np.sum(pts_labels == 0)),
                "anomaly_points": int(np.sum(pts_labels == 1)),
                "normal_objects": int(np.sum(obj_labels == 0)),
                "anomaly_objects": int(np.sum(obj_labels == 1)),
            }

            all_class_results[current_class] = class_results

            if output_dir:
                dist_dir = os.path.join(output_dir, "distribution")
                os.makedirs(dist_dir, exist_ok=True)
                dist_path = os.path.join(dist_dir, f"{current_class}_object_score_distribution.png")
                self.plot_score_distribution(obj_scores, obj_labels, dist_path)
                print(f"  {current_class}: 异常分数分布图已保存到: {dist_path}")

                os.makedirs(output_dir, exist_ok=True)
                results_filename = f"3d_evaluation_results_{current_class}.json"
                detailed_filename = f"3d_detailed_scores_{current_class}.npz"

                results_path = os.path.join(output_dir, results_filename)
                with open(results_path, 'w', encoding='utf-8') as f:
                    json.dump(class_results, f, ensure_ascii=False, indent=2)
                print(f"  {current_class}: 3D评估结果已保存到: {results_path}")

                detailed_path = os.path.join(output_dir, detailed_filename)
                np.savez_compressed(detailed_path,
                                    point_scores=pts_scores,
                                    point_labels=pts_labels,
                                    object_scores=obj_scores,
                                    object_labels=obj_labels)
                print(f"  {current_class}: 详细分数数据已保存到: {detailed_path}")

        return all_class_results


# ============================================================================
# Part 3: 汇总相关（来自 summarize_aurocs.py）
# ============================================================================

def try_get(d, keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def to_float(x):
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        return None


def infer_class_from_path(path):
    import re
    base = os.path.basename(path)
    name = os.path.splitext(base)[0]
    m = re.search(r"(?:^|[_-])(b14_)?([A-Za-z0-9]+)$", name)
    if m:
        return m.group(2)
    return os.path.basename(os.path.dirname(path))


def extract_metrics(j):
    srcs = [j]
    if isinstance(j.get("metrics"), dict):
        srcs.append(j["metrics"])

    obj_keys = [
        "object_auroc", "object-AUROC", "obj_auroc", "auroc_object", "AUROC_object",
        "image_auroc", "view_auroc"
    ]
    pt_keys = [
        "point_auroc", "points_auroc", "pixel_auroc", "pcd_auroc", "auroc_point", "AUROC_point"
    ]
    cls_keys = ["class", "class_name", "category", "cls", "label"]

    obj = None
    pt = None
    cls = None
    for src in srcs:
        if obj is None:
            obj = try_get(src, obj_keys)
        if pt is None:
            pt = try_get(src, pt_keys)
        if cls is None:
            cls = try_get(src, cls_keys)
    return cls, to_float(obj), to_float(pt)


def collect_results(root, pattern):
    from glob import iglob
    rows = []
    for path in iglob(os.path.join(root, "**", pattern), recursive=True):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        cls, obj, pt = extract_metrics(data)
        if not cls:
            cls = infer_class_from_path(path)

        rows.append({
            "class": cls,
            "object_auroc": obj,
            "point_auroc": pt,
        })
    return rows


def mean_ignore_none(vals):
    nums = [v for v in vals if isinstance(v, (int, float))]
    return float(sum(nums) / len(nums)) if nums else float("nan")


def run_summary(results_root, out_csv=None, out_json=None, pattern="*.json"):
    rows = collect_results(results_root, pattern)
    if not rows:
        print("未找到任何结果JSON。")
        return

    avg_obj = mean_ignore_none([r.get("object_auroc") for r in rows])
    avg_pt = mean_ignore_none([r.get("point_auroc") for r in rows])

    print("\n===== Per-class AUROC =====")
    for r in rows:
        print(f"class={r['class']:<20} object_auroc={r['object_auroc']!s:<10} point_auroc={r['point_auroc']!s:<10}")

    print("\n===== Overall Average =====")
    print(f"avg_object_auroc={avg_obj}")
    print(f"avg_point_auroc={avg_pt}")

    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["class", "object_auroc", "point_auroc"])
            for r in rows:
                w.writerow([r["class"], r["object_auroc"], r["point_auroc"]])
            w.writerow([])
            w.writerow(["AVERAGE", avg_obj, avg_pt])
        print(f"已导出CSV: {out_csv}")

    if out_json:
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        out = {
            "rows": rows,
            "average": {"object_auroc": avg_obj, "point_auroc": avg_pt},
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"已导出JSON: {out_json}")


# ============================================================================
# Part 4: 主流程
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="端到端: 训练 SAE -> 3D 评估 -> 汇总 AUROC")
    # 数据与结果
    parser.add_argument('--root', type=str, required=True, help='数据集根目录')
    parser.add_argument('--dataset_name', type=str, default=None, help='数据集名称(默认取 root 的 basename)')
    parser.add_argument('--result_dir', type=str, default='./result_all', help='结果根目录')
    parser.add_argument('--classes', type=str, nargs='*', default=None, help='要处理的类别列表(默认全部)')
    parser.add_argument('--orig_pcd_base', type=str, default='/mnt/d/lz/data/Real3D-AD-PCD_ransac', help='原始点云与GT根目录')
    # 训练
    parser.add_argument('--model', type=str, default='dinov2_vitb14', help='DINOv2 模型名称')
    parser.add_argument('--device', type=str, default='cuda:1')
    parser.add_argument('--layer_idx_list', nargs='+', type=int, default=[2, 3, 4, 5, 6, 7, 8, 9])
    parser.add_argument('--fuse', type=str, default='mean', choices=['mean', 'last', 'cat'])
    parser.add_argument('--image_size', type=int, default=336)
    parser.add_argument('--patch_size', type=int, default=14)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--dict_size', type=int, default=12288)
    parser.add_argument('--top_k', type=int, default=16)
    parser.add_argument('--train_epoch', type=int, default=150)
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--shot', type=int, default=None, help='每类训练样本数(默认 None=全部样本)')
    # 评估
    parser.add_argument('--agg', type=str, default='mean', choices=['max', 'mean'])
    parser.add_argument('--top_ratio', type=float, default=0.01)
    #可视化
    parser.add_argument('--visualize_2d', type=bool, default=False, help='是否可视化2D异常图')
    parser.add_argument('--visualize_3d', type=bool, default=False, help='是否保存异常分数点云txt(传播到full point之后)')
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = {
            "batch_size": args.batch_size,
            "act_size": 768,
            "dict_size": args.dict_size,
            "top_k": args.top_k,
            "top_k_aux": 512,
            "l1_coeff": 0,
            "aux_penalty": (1 / 32),
            "n_batches_to_dead": 2,
            "seed": 42,
            "learning_rate": args.learning_rate,
            "num_epochs": args.train_epoch,
            "device": args.device,
            "dtype": torch.float32,
        }
    if args.model=="dinov2_vitb14":
        cfg["act_size"] = 768
        cfg["dict_size"]=768*16
    elif args.model=="dinov2_vitl14":
        cfg["act_size"] = 1024
        cfg["dict_size"]=1024*16
    elif args.model=="dinov2_vitg14_reg":
        cfg["act_size"] = 1536
        cfg["dict_size"]=1536*16

    dataset_name = args.dataset_name or os.path.basename(os.path.normpath(args.root))
    shot_label = f"{args.shot}-shot" if args.shot is not None else "all-shot"
    run_folder = f"{dataset_name}_topk{args.top_k}_dict{cfg['dict_size']}_{shot_label}"
    result_root = os.path.join(args.result_dir, run_folder)

    models_dir = os.path.join(result_root, "models")
    eval_dir = os.path.join(result_root, "eval")
    summary_dir = os.path.join(result_root, "summary")
    for d in (models_dir, eval_dir, summary_dir):
        os.makedirs(d, exist_ok=True)


    if args.classes:
        classes = list(args.classes)
    else:
        classes = sorted([d for d in os.listdir(args.root) if os.path.isdir(os.path.join(args.root, d))])

    print(f"  数据集: {dataset_name}  类别数: {len(classes)}")
    print(f"  配置: top_k={cfg['top_k']} dict_size={cfg['dict_size']} epochs={cfg['num_epochs']} "
          f"shot={args.shot} device={cfg['device']} agg={args.agg}")
    print(f"  结果目录: {result_root}")

    for cls in classes:
        print("\n" + "#" * 120)
        print(f"# 类别: {cls}")
        print("#" * 120)
        try:
            # ---- 训练 ----
            output_dir = generate_output_dir(models_dir, cls, cfg)
            os.makedirs(output_dir, exist_ok=True)

            training_tokens = collect_training_tokens(
                args.root, cls, model_name=args.model,
                device=cfg['device'], cfg=args, shot=args.shot,
            )
            train_sae(training_tokens, class_name=cls, cfg=cfg, output_dir=output_dir)

            sae_model_path = os.path.join(output_dir, 'sae_model_best.pt')
            threshold_path = os.path.join(output_dir, 'global_threshold.json')

            # ---- 评估 ----
            analyzer = AnomalyAnalyzer(
                args.root, sae_model_path, threshold_path,
                model_name=args.model, target_classes=[cls], device=cfg['device'],
                layer_idx_list=args.layer_idx_list, fuse=args.fuse,
                image_size=args.image_size, patch_size=args.patch_size,
                orig_base=args.orig_pcd_base,
            )
            analyzer.evaluate_3d_point_and_object(
                output_dir=eval_dir, agg=args.agg, top_ratio=args.top_ratio,
                class_name=cls, visualize_2d=args.visualize_2d,
                visualize_3d=args.visualize_3d,
            )
            del analyzer
            torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            print(f"[错误] 类别 {cls} 处理失败: {e}")
            traceback.print_exc()
            continue

    # ---- 汇总 ----
    print("\n" + "#" * 120)
    print("# 汇总 AUROC")
    print("#" * 120)
    run_summary(
        results_root=eval_dir,
        pattern="*.json",
        out_csv=os.path.join(summary_dir, "summary.csv"),
        out_json=os.path.join(summary_dir, "summary.json"),
    )

    print(f"\n✓ 全部完成，结果保存在: {result_root}")

if __name__ == '__main__':
    main()
