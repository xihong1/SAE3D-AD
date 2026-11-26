#!/bin/bash
# ============================================================
# 端到端：训练 SAE -> 3D 评估 -> 汇总 AUROC
# 结果统一保存在 ./result_all/<dataset>_topk<topk>_dict<dict>_<shot>-shot/
# ============================================================


root="/mnt/d/syl/data/Anomaly-ShapeNet-rendered-1036-ransac"   # 数据集根目录（渲染图）
orig_pcd_base="/mnt/d/lz/data/Anomaly-ShapeNet-v2_ransac/dataset/pcd"   # 原始点云与 GT 根目录

python ./train_eval_3dsae.py \
    --root "$root" \
    --dataset_name "Anomaly-ShapeNet-v2" \
    --orig_pcd_base "$orig_pcd_base" \
    --result_dir "./result_all/model_dinov2_vitgaint_reg/anomalyShapeNet-1036-visualize" \
    --model "dinov2_vitg14_reg" \
    --device "cuda:3" \
    --shot 4 \
    --batch_size 128 \
    --top_k 16 \
    --train_epoch 150 \
    --agg "mean" \
    --top_ratio 0.01 \
    --layer_idx_list 22 23 24 25 26 27 28 \
    --fuse "mean" \
    --visualize_3d True
