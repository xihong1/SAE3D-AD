# SAE3D-AD

[English](README.md) | **简体中文**

SAE3D-AD 是一个基于**稀疏 2D 特征**的 3D 点云异常检测框架。它将点云从多个视角渲染为图像，用**冻结的 DINOv2** 提取特征，并在每类的正常特征上训练一个 **BatchTopK 稀疏自编码器（SAE）**。重建残差作为异常分数，再通过记录的 2D–3D 对应关系反投影回点云。框架不训练 3D 主干网络，只用少量正常样本为每个类别训练轻量 SAE。

支持的数据集：

- **Real3D-AD** —— 12 类
- **Anomaly-ShapeNet-v2** —— 40 类

示例脚本默认使用 **4-shot** 训练，也支持 1-shot / all-shot。

---

## 方法概览

```
已对齐点云（预先 RANSAC 对齐）
   │
   ├─ 绕 X 轴旋转 9 个视角：[-144°, -108°, ..., 144°]
   │     ├─ Open3D 渲染 1036×1036 → 缩放 336×336      (view_*.png)
   │     └─ 记录 3D→2D 坐标与可见性                    (view_*_cor.npy)
   │
   ├─ 冻结 DINOv2（ViT-G/14 with registers），融合第 22–28 层
   │     24×24 patch token；用前景掩码去掉背景 token
   │
   ├─ 每类训练一个 BatchTopK SAE（16× 过完备，top-k = 16，仅用正常样本）
   │     正常 token 重建误差小，异常 token 重建误差大
   │
   ├─ 异常分数 = 1 − cos(feature, reconstruction)
   │     视图分数   = 该视图 top-1% token 分数的均值
   │     样本分数   = 各视图分数的最大值
   │
   ├─ 按 view_*_cor.npy 把像素分数反投影到 3D 点，
   │     对看到该点的多个视角取均值
   │
   ├─ 用 kNN（k = 3）把渲染点云分数传播到全分辨率原始点云
   │
   └─ 点级分数 → Point AUROC / AUPR
       对象分数 = top-1% 点分数的均值 → Object AUROC / AUPR
```

---

## 仓库结构

```
SAE3D-AD/
├── README.md                    # 英文（默认）
├── README_zh.md                 # 中文
├── train_eval_3dsae.py          # 端到端：特征提取 → SAE 训练 → 3D 评估 → 汇总
├── train_eval_3dsae.sh          # Anomaly-ShapeNet-v2 一键脚本
├── train_eval_3dsae_real3d.sh   # Real3D-AD 一键脚本
├── sae.py                       # BatchTopK 稀疏自编码器
├── utils_dino.py                # DINOv2 加载、多层 token 提取、掩码工具
├── requirements.txt
└── mut_view/                    # 数据预处理：多视角渲染
    ├── utils.py
    ├── multiview_real3d.py                  # Real3D-AD：9 视角 + 2D–3D 对应
    ├── multiview_anomalyshapenet.py         # Anomaly-ShapeNet-v2：9 视角
    ├── multiview_add3view.py                # 可选：补渲染 view 9–11
    ├── multiview_add3view_v2.py             # 可选：在已有渲染结果上补 view 9–11
    └── multiview_anomalyshapenet_add3view.py
```

仓库**不包含**数据集、渲染图、SAE 权重、训练日志和评估结果，需按下面步骤自行生成。

---

## 环境配置

代码在名为 **`3dsae`** 的 Conda 环境（Python 3.10）下开发和测试。

```bash
conda create -n 3dsae python=3.10 -y
conda activate 3dsae

# PyTorch (CUDA 12.6)
pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126

# 其余依赖（国内可走镜像）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### DINOv2

`utils_dino.py` 通过 `torch.hub.load(..., source='local')` 从本地仓库加载 DINOv2：

```bash
git clone https://github.com/facebookresearch/dinov2.git /path/to/dinov2
```

然后修改 `utils_dino.py` 第 5 行：

```python
os.environ['DINOV2_DIR'] = r'/path/to/dinov2'
```

首次运行会自动下载预训练权重，可通过 `TORCH_HOME` 指定缓存目录。示例脚本使用 `dinov2_vitg14_reg`；也支持 `dinov2_vitb14`（768 维）和 `dinov2_vitl14`（1024 维）。

---

## 数据准备

### 1. 原始点云

渲染脚本假设点云已经**按类别对齐到模板**（即 `*_ransac` 目录）。

**Real3D-AD**

```
Real3D-AD-PCD_ransac/
├── airplane/
│   ├── train/*.pcd          # 正常训练样本
│   ├── test/*.pcd           # 测试样本（文件名含 "good" 为正常）
│   └── gt/*.txt             # x y z label（空白分隔）
├── candybar/
└── ...                      # 12 类
```

**Anomaly-ShapeNet-v2**

```
Anomaly-ShapeNet-v2_ransac/dataset/pcd/
├── ashtray0/
│   ├── train/*.pcd
│   ├── test/*.pcd           # 文件名含 "positive" 为正常
│   └── GT/*.txt             # x y z label（逗号分隔）
└── ...                      # 40 类
```

评估代码同时兼容 `gt` / `GT` 目录名和两种 GT 分隔符。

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

每个点云的处理流程：

1. 重采样到 `336 × 336 = 112,896` 个点；
2. 绕 X 轴旋转 `[-144, -108, -72, -36, 0, 36, 72, 108, 144]°`；
3. 以 `1036 × 1036` 渲染，缩放为 `336 × 336`，并记录 2D–3D 对应关系。

无显示器的服务器需要虚拟显示：

```bash
xvfb-run -a python multiview_real3d.py --data_path ...
```

**输出目录**（由输入路径中的 `*_ransac` 字符串替换得到）：

```
Real3D-rendered-1036-ransac/<class>/
├── train/good/
│   ├── 2d_rendering/<sample>/view_{0..8}.png   # 9 个视角渲染图
│   ├── 2d_gt/<sample>/view_{i}_gt.png
│   ├── 2d_3d_cor/<sample>/view_{i}_cor.npy     # (N, 3): [u, v, visibility]
│   ├── pcd/<sample>.pcd                        # 112,896 点渲染点云
│   └── gt_pcd/<sample>.pcd
└── test/{good,anomaly}/                        # 结构同上
```

> 输出路径通过字符串替换计算（`Real3D-AD-PCD_ransac` → `Real3D-rendered-1036-ransac`，`Anomaly-ShapeNet-v2_ransac/dataset/pcd` → `Anomaly-ShapeNet-rendered-1036-ransac`）。输入目录必须包含上述子串；如需自定义输出位置，请修改 `process_directory()`。

#### 可选：12 视角

`multiview_add3view.py` 从原始点云补渲染 `view_9–11`（角度 `-126° / -54° / 90°`）；`multiview_add3view_v2.py` 直接在已有渲染结果上补视图，不重写 `pcd/`。当前评估代码固定遍历 `range(9)`，使用 12 视角需要修改该循环。

---

## 训练与评估

### 1. 配置路径

修改运行脚本顶部的路径，例如 `train_eval_3dsae.sh`：

```bash
root="/mnt/d/syl/data/Anomaly-ShapeNet-rendered-1036-ransac"
orig_pcd_base="/mnt/d/lz/data/Anomaly-ShapeNet-v2_ransac/dataset/pcd"
result_dir="./result_all/model_dinov2_vitgaint_reg/anomalyShapeNet-1036-visualize"
```

### 2. 运行

```bash
conda activate 3dsae

# Anomaly-ShapeNet-v2（40 类）
bash train_eval_3dsae.sh

# Real3D-AD（12 类）
bash train_eval_3dsae_real3d.sh
```

`train_eval_3dsae.py` 会为每个类别依次收集正常 token、训练 SAE、计算点级/对象级指标，最后汇总所有类别。

### 3. 主要参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--root` | 必填 | 渲染数据根目录 |
| `--orig_pcd_base` | — | 原始点云与 GT 根目录 |
| `--dataset_name` | `root` 的 basename | 结果目录名 |
| `--result_dir` | `./result_all` | 结果根目录 |
| `--classes` | 全部 | 指定类别 |
| `--model` | `dinov2_vitb14` | DINOv2 模型名 |
| `--device` | `cuda:1` | 运行设备 |
| `--shot` | `None`（全量） | 每类训练样本数，如 `4` |
| `--batch_size` | 128 | SAE batch 大小 |
| `--dict_size` | 模型维度 × 16 | SAE 字典大小 |
| `--top_k` | 16 | 每个样本保留的激活数 |
| `--train_epoch` | 150 | SAE 训练轮数 |
| `--layer_idx_list` | `2..9` | 参与融合的 DINOv2 层；ViT-G 用 `22..28` |
| `--fuse` | `mean` | 多层融合方式（`mean` / `last` / `cat`） |
| `--agg` | `mean` | 多视角聚合方式（`mean` / `max`） |
| `--top_ratio` | 0.01 | 对象分数使用的 top 比例 |
| `--visualize_2d` | False | 保存 2D 异常热力图 |
| `--visualize_3d` | False | 保存全点云分数 txt（可用 CloudCompare 查看） |

### 4. 训练细节

- 每类一个 SAE：Adam，lr `3e-4`，余弦退火，150 epochs，batch 128，梯度裁剪 norm 10；
- BatchTopK 精确控制稀疏度（每样本 top-16），不使用 L1 惩罚；
- 死亡特征辅助损失用于重新激活长期未使用的字典项；
- 全局阈值为最后一轮所有非零激活最小值的均值。

### 5. 输出结构

```
result_all/<dataset>_topk16_dict<dict>_<shot>-shot/
├── models/<class>/bs128_dict<...>_topk16_epochs150/
│   ├── sae_model_best.pt
│   ├── sae_model_final.pt
│   ├── global_threshold.json
│   └── logs/                                # TensorBoard
├── eval/
│   ├── 3d_evaluation_results_<class>.json   # 点级/对象级 AUROC 与 AUPR
│   ├── 3d_detailed_scores_<class>.npz
│   └── distribution/<class>_object_score_distribution.png
└── summary/
    ├── summary.csv
    └── summary.json                         # 各类指标与均值
```

---

## 致谢

本实现基于 [DINOv2](https://github.com/facebookresearch/dinov2)、[Open3D](https://www.open3d.org/) 与 BatchTopK 稀疏自编码器，感谢 Real3D-AD、Anomaly-ShapeNet 数据集作者。
