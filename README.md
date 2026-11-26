# SAE3D-AD

**Improving 3D Anomaly Detection by Sparse 2D Features** — ICASSP 2026 投稿

SAE3D-AD 是一个面向 3D 点云工业异常检测的框架：把**冻结的 2D 视觉基础模型（DINOv2）**的多视角特征，通过**BatchTopK 稀疏自编码器（SAE）**建模为每类正常的稀疏字典，用**重建残差**作为异常分数，再经 3D↔2D 对应关系反投影回点云，得到点级定位与对象级检测结果。框架不训练任何 3D 主干，仅在每类少量正常样本上训练轻量 SAE。

- 数据集：**Real3D-AD**（12 类）、**Anomaly-ShapeNet-v2**（40 类）
- 训练样本：脚本示例为 **4-shot**（支持 1-shot / all-shot）
- 评价指标：Point-level / Object-level AUROC、AUPR

---

## 方法流程

```
点云 (RANSAC 预对齐)
   │
   ├─ 9 个视角绕 X 轴旋转 [-144°, -108°, ..., 144°]
   │     ├─ Open3D 渲染 1036×1036 → 缩放 336×336  (view_*.png)
   │     └─ 同步记录 3D→2D 投影坐标与可见性       (view_*_cor.npy)
   │
   ├─ 冻结 DINOv2 (ViT-G/14 + registers)，取第 22–28 层 patch token 平均融合
   │     24×24 token 网格，前景掩码 (非黑像素) 过滤背景 token
   │
   ├─ 每个类别训练一个 BatchTopK SAE（16× 过完备字典，top-k=16，仅用正常样本）
   │     正常 token 重建残差小，异常 token 落在正常子空间外、残差大
   │
   ├─ 异常分数 = 1 − cos(feature, reconstruction)
   │     视图分数 = 该视图 top-1% token 分数均值
   │     样本分数 = 各视图分数的最大值
   │
   ├─ 像素分数按 view_*_cor.npy 反投影到 3D 点，多视角取均值
   │
   ├─ kNN (k=3) 把渲染点云分数传播到全分辨率原始点云
   │
   └─ 点级分数 → Point AUROC/AUPR
        对象分数 = 最高 1% 点分数的均值 → Object AUROC/AUPR
```

---

## 仓库结构

```
SAE3D-AD/
├── train_eval_3dsae.py          # 端到端主程序：特征缓存 → SAE 训练 → 3D 评估 → 汇总
├── train_eval_3dsae.sh          # Anomaly-ShapeNet-v2 一键运行脚本
├── train_eval_3dsae_real3d.sh   # Real3D-AD 一键运行脚本
├── sae.py                       # BatchTopK 稀疏自编码器
├── utils_dino.py                # DINOv2 加载、多层 token 提取、掩码下采样
├── requirements.txt             # 核心依赖
└── mut_view/                    # 数据预处理：多视角投影渲染
    ├── utils.py                 # 点云读写 / 旋转 / 3D→2D 可见性计算
    ├── multiview_real3d.py      # Real3D-AD：渲染 9 视角 + 2D-3D 对应
    ├── multiview_anomalyshapenet.py  # Anomaly-ShapeNet-v2：渲染 9 视角
    ├── multiview_add3view.py         # 【可选】补渲染 view 9–11（12 视角实验）
    ├── multiview_add3view_v2.py      # 【可选】在已渲染结果上补 view 9–11
    └── multiview_anomalyshapenet_add3view.py
```

> 仓库**不包含**数据集、渲染结果、SAE 权重、训练日志与评估结果（`result_all/`、`sae_models/`、`logs/` 等），均需按下文流程在本地生成。

---

## 环境配置

服务器环境名：**`3dsae`**（Python 3.10）。

```bash
conda create -n 3dsae python=3.10 -y
conda activate 3dsae

# PyTorch (CUDA 12.6)
pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126

# 其余依赖（建议清华镜像）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### DINOv2 本地仓库

`utils_dino.py` 通过 `torch.hub.load(..., source='local')` 加载 DINOv2，需要本地克隆官方仓库：

```bash
git clone https://github.com/facebookresearch/dinov2.git /path/to/dinov2
```

然后修改 `utils_dino.py` 第 5 行的路径：

```python
os.environ['DINOV2_DIR'] = r'/path/to/dinov2'
```

首次运行会自动下载预训练权重到 PyTorch Hub 缓存（可用 `TORCH_HOME` 指定缓存目录）。本项目使用 `dinov2_vitg14_reg`（ViT-G/14 with registers）；代码同时支持 `dinov2_vitb14`（768 维）、`dinov2_vitl14`（1024 维）。

---

## 数据准备

### 1. 原始点云（需预先 RANSAC 对齐）

多视角渲染脚本假设输入点云已经**按类别对齐到模板**（目录名中的 `*_ransac`）。

**Real3D-AD** 目录结构：

```
Real3D-AD-PCD_ransac/
├── airplane/
│   ├── train/*.pcd          # 正常训练样本（4 个/类）
│   ├── test/*.pcd           # 测试样本（文件名含 "good" 为正常）
│   └── gt/*.txt             # GT: x y z label（空白分隔）
├── candybar/
└── ...                      # 共 12 类
```

**Anomaly-ShapeNet-v2** 目录结构：

```
Anomaly-ShapeNet-v2_ransac/dataset/pcd/
├── ashtray0/
│   ├── train/*.pcd
│   ├── test/*.pcd           # 文件名含 "positive" 为正常
│   └── GT/*.txt             # GT: x y z label（逗号分隔）
└── ...                      # 共 40 类
```

> 主程序同时兼容 GT 目录大小写（`gt` / `GT`）和两种分隔符（空格 / 逗号）。

### 2. 多视角渲染

```bash
cd mut_view

# Real3D-AD
python multiview_real3d.py \
    --data_path /path/to/Real3D-AD-PCD_ransac

# Anomaly-ShapeNet-v2
python multiview_anomalyshapenet.py \
    --data_path /path/to/Anomaly-ShapeNet-v2_ransac/dataset/pcd
```

- 每个点云先统一采样/插值到 `336×336 = 112,896` 个点，再按 9 个 X 轴旋转角
  `[-144, -108, -72, -36, 0, 36, 72, 108, 144]°` 分别渲染；
- 渲染窗口为 `1036×1036`，保存前缩放到 `336×336`；
- 无显示器的服务器需用虚拟显示：
  ```bash
  xvfb-run -a python multiview_real3d.py --data_path ...
  ```

**输出目录**（脚本通过字符串替换 `*_ransac` 源路径得到输出根目录）：

```
Real3D-rendered-1036-ransac/<class>/
├── train/good/
│   ├── 2d_rendering/<sample>/view_{0..8}.png   # 9 视角渲染图（336×336）
│   ├── 2d_gt/<sample>/view_{i}_gt.png          # 视角 GT 可视化
│   ├── 2d_3d_cor/<sample>/view_{i}_cor.npy     # (N,3): [u, v, visibility]
│   ├── pcd/<sample>.pcd                        # 112,896 点渲染点云
│   └── gt_pcd/<sample>.pcd
└── test/{good,anomaly}/                        # 结构同上
```

> 注意：`process_directory()` 用 `root.replace("Real3D-AD-PCD_ransac", "Real3D-rendered-1036-ransac")` 推导输出路径，输入目录名必须包含该子串；Anomaly-ShapeNet 同理（`Anomaly-ShapeNet-v2_ransac/dataset/pcd` → `Anomaly-ShapeNet-rendered-1036-ransac`）。如需输出到其他位置，请修改脚本中的替换逻辑。

#### 【可选】12 视角扩展

`multiview_add3view.py` 在原 9 视角基础上补渲染 `view_9..11`（角度 `-126° / -54° / 90°`）；`multiview_add3view_v2.py` 则直接在已渲染结果目录上补视图，不会重写 `pcd/`。注意：主程序的 `compute_anomaly_score()` 目前硬编码 `range(9)`，使用 12 视角需自行修改读取逻辑。

---

## 训练与评估（端到端）

主入口为 `train_eval_3dsae.sh`。先按实际路径修改脚本顶部的三个变量：

```bash
root="/mnt/d/syl/data/Anomaly-ShapeNet-rendered-1036-ransac"  # 渲染图根目录
orig_pcd_base="/mnt/d/lz/data/Anomaly-ShapeNet-v2_ransac/dataset/pcd"  # 原始点云 + GT 根目录
result_dir="./result_all/model_dinov2_vitgaint_reg/anomalyShapeNet-1036-visualize"
```

然后运行：

```bash
conda activate 3dsae

# Anomaly-ShapeNet-v2（40 类）
bash train_eval_3dsae.sh

# Real3D-AD（12 类）
bash train_eval_3dsae_real3d.sh
```

主程序 `train_eval_3dsae.py` 对每个类别依次完成：**收集正常 token → 训练 SAE → 评估 3D 点级/对象级指标 → 汇总 AUROC**。

### 主要参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--root` | 必填 | 渲染数据根目录 |
| `--orig_pcd_base` | — | 原始点云与 GT 根目录 |
| `--dataset_name` | root 的 basename | 结果目录名 |
| `--result_dir` | `./result_all` | 结果根目录 |
| `--classes` | 全部 | 指定类别列表 |
| `--model` | `dinov2_vitb14` | DINOv2 模型名 |
| `--device` | `cuda:1` | 运行设备 |
| `--shot` | `None`（全量） | 每类训练样本数，如 4 |
| `--batch_size` | 128 | SAE 训练 batch |
| `--dict_size` | 模型维度 × 16 | SAE 字典大小（代码按模型自动设置） |
| `--top_k` | 16 | BatchTopK 每样本保留激活数 |
| `--train_epoch` | 150 | SAE 训练轮数 |
| `--layer_idx_list` | `2..9` | DINOv2 融合层；ViT-G 推荐 `22..28` |
| `--fuse` | `mean` | 多层融合方式（`mean/last/cat`） |
| `--agg` | `mean` | 多视角反投影聚合（`mean/max`） |
| `--top_ratio` | 0.01 | 对象分数取 top-1% 点 |
| `--visualize_2d` | False | 保存 2D 异常热力图 |
| `--visualize_3d` | False | 保存全点云异常分数 txt（CloudCompare 可查看） |

### 训练细节

- 每类单独训练：Adam，lr `3e-4`，cosine annealing，150 epochs，batch 128，梯度裁剪 `norm=10`；
- BatchTopK 精确控制稀疏度（每样本 top-16），不使用 L1 惩罚；辅以死亡特征复活损失；
- 全局阈值 `θ` = 最后一轮所有非零激活的最小值的均值，评估时用于阈值过滤模式；
- 保存 `sae_model_best.pt`、`sae_model_final.pt`、`global_threshold.json` 与 TensorBoard 日志。

### 输出结构

```
result_all/<dataset>_topk16_dict<dict>_<shot>-shot/
├── models/<class>/bs128_dict<...>_topk16_epochs150/
│   ├── sae_model_best.pt
│   ├── sae_model_final.pt
│   ├── global_threshold.json
│   └── logs/                          # TensorBoard
├── eval/
│   ├── 3d_evaluation_results_<class>.json   # point/object AUROC、AUPR
│   ├── 3d_detailed_scores_<class>.npz       # 逐点/逐样本分数
│   └── distribution/<class>_object_score_distribution.png
└── summary/
    ├── summary.csv
    └── summary.json                   # 各类别指标 + 均值
```

---

## 实验结果（论文）

4-shot 设置下：

| 数据集 | Object AUROC | Point AUROC |
|---|---|---|
| Real3D-AD (12 类) | **82.2** | **91.2** |
| Anomaly-ShapeNet (40 类) | **93.1** | **91.0** |

- **1-shot** 时 Real3D-AD 仍可达 **81.7** Object AUROC；
- 去掉多视角（单视角）时 Real3D-AD Object AUROC 降至 **58.0**，多视角聚合是主要增益来源；
- 用 PCA 替换 SAE 后 Real3D-AD Object AUROC 降至 **73.6**，说明增益来自稀疏过完备字典而非一般子空间重建；
- 具体消融（主干规模、token 稀疏度 k、视角数、shot 数、渲染分辨率等）见论文。

---

## 常见问题

- **Open3D 渲染报显示相关错误**：无头服务器使用 `xvfb-run -a python ...`。
- **显存不足**：减小 `--batch_size` 或 `--top_k`；ViT-G 特征维度 1536，字典大小 24,576。
- **DINOv2 加载失败**：确认 `utils_dino.py` 中 `DINOV2_DIR` 指向已克隆的官方仓库，且权重已缓存。
- **缺少 GT / 样本被跳过**：异常样本必须有对应 GT txt；缺失时程序会打印警告并跳过该样本。
- **结果目录体积大**：`--visualize_3d` 会为每个样本保存全点云 txt，几十类跑完可达数百 GB，按需开启。

---

## 引用

```bibtex
@inproceedings{sae3dad2026,
  title     = {SAE3D-AD: Improving 3D Anomaly Detection by Sparse 2D Features},
  author    = {Zhang, Li and Li, Shengyuan and Wang, Dongsheng},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2026}
}
```

## 致谢

本工作基于 [DINOv2](https://github.com/facebookresearch/dinov2)、[Open3D](https://www.open3d.org/) 与 BatchTopK 稀疏自编码器实现，感谢 Real3D-AD、Anomaly-ShapeNet 数据集的作者。
