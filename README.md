# SAE3D-AD

**English** | [简体中文](README_zh.md)

SAE3D-AD is a 3D point cloud anomaly detection framework built on **sparse 2D features**. It renders each point cloud from multiple views, extracts features with a **frozen DINOv2** vision backbone, and learns a per-class **BatchTopK sparse autoencoder (SAE)** over normal features. The reconstruction residual serves as the anomaly score, which is then projected back to the 3D points through the recorded 2D–3D correspondence. No 3D backbone is trained; only a lightweight SAE is fitted on a few normal samples per class.

Supported benchmarks:

- **Real3D-AD** — 12 classes
- **Anomaly-ShapeNet-v2** — 40 classes

The provided scripts use **4-shot** training by default and also support 1-shot / all-shot settings.

---

## Method overview

```
Aligned point cloud (RANSAC pre-alignment)
   │
   ├─ Render 9 views by rotating around X: [-144°, -108°, ..., 144°]
   │     ├─ Open3D render 1036×1036 → resize 336×336      (view_*.png)
   │     └─ Record 3D→2D coordinates and visibility        (view_*_cor.npy)
   │
   ├─ Frozen DINOv2 (ViT-G/14 with registers), average of layers 22–28
   │     24×24 patch tokens; foreground mask removes background tokens
   │
   ├─ Train one BatchTopK SAE per class (16× overcomplete, top-k = 16,
   │     normal data only). Normal tokens reconstruct well; anomalies do not.
   │
   ├─ Anomaly score = 1 − cos(feature, reconstruction)
   │     view score   = mean of top-1% token scores
   │     sample score = max over views
   │
   ├─ Project pixel scores back to 3D points via view_*_cor.npy;
   │     average over views that see each point
   │
   ├─ Propagate scores from the rendered cloud to the full-resolution
   │     point cloud with kNN (k = 3)
   │
   └─ Point-level score  → Point AUROC / AUPR
        Object score = mean of top-1% point scores → Object AUROC / AUPR
```

---

## Repository structure

```
SAE3D-AD/
├── README.md                    # English (default)
├── README_zh.md                 # Chinese
├── train_eval_3dsae.py          # End-to-end: features → SAE training → 3D eval → summary
├── train_eval_3dsae.sh          # One-command script for Anomaly-ShapeNet-v2
├── train_eval_3dsae_real3d.sh   # One-command script for Real3D-AD
├── sae.py                       # BatchTopK sparse autoencoder
├── utils_dino.py                # DINOv2 loading, multi-layer token extraction, mask utils
├── requirements.txt
└── mut_view/                    # Data preprocessing: multi-view rendering
    ├── utils.py
    ├── multiview_real3d.py                  # Real3D-AD: 9 views + 2D–3D correspondence
    ├── multiview_anomalyshapenet.py         # Anomaly-ShapeNet-v2: 9 views
    ├── multiview_add3view.py                # Optional: render views 9–11
    ├── multiview_add3view_v2.py             # Optional: add views 9–11 to existing output
    └── multiview_anomalyshapenet_add3view.py
```

The repository does **not** include datasets, rendered images, SAE checkpoints, training logs, or evaluation results. They are generated with the steps below.

---

## Environment

The code is developed and tested with a Conda environment named **`3dsae`** (Python 3.10).

```bash
conda create -n 3dsae python=3.10 -y
conda activate 3dsae

# PyTorch (CUDA 12.6)
pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126

# Other dependencies (a mirror works well in China)
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### DINOv2

`utils_dino.py` loads DINOv2 from a local clone through `torch.hub.load(..., source='local')`:

```bash
git clone https://github.com/facebookresearch/dinov2.git /path/to/dinov2
```

Then set the path in `utils_dino.py` (line 5):

```python
os.environ['DINOV2_DIR'] = r'/path/to/dinov2'
```

Pretrained weights are downloaded automatically on first use; set `TORCH_HOME` to choose the cache directory. The example scripts use `dinov2_vitg14_reg`; `dinov2_vitb14` (768-d) and `dinov2_vitl14` (1024-d) are also supported.

---

## Data preparation

### 1. Raw point clouds

The rendering scripts assume that point clouds are already **aligned to a per-class template** (the `*_ransac` folders).

**Real3D-AD**

```
Real3D-AD-PCD_ransac/
├── airplane/
│   ├── train/*.pcd          # normal training samples
│   ├── test/*.pcd           # test samples (name contains "good" → normal)
│   └── gt/*.txt             # x y z label (whitespace-separated)
├── candybar/
└── ...                      # 12 classes
```

**Anomaly-ShapeNet-v2**

```
Anomaly-ShapeNet-v2_ransac/dataset/pcd/
├── ashtray0/
│   ├── train/*.pcd
│   ├── test/*.pcd           # name contains "positive" → normal
│   └── GT/*.txt             # x y z label (comma-separated)
└── ...                      # 40 classes
```

The evaluation code handles both `gt` / `GT` directory names and both GT delimiters.

### 2. Multi-view rendering

```bash
cd mut_view

# Real3D-AD
python multiview_real3d.py \
    --data_path /path/to/Real3D-AD-PCD_ransac

# Anomaly-ShapeNet-v2
python multiview_anomalyshapenet.py \
    --data_path /path/to/Anomaly-ShapeNet-v2_ransac/dataset/pcd
```

For each point cloud:

1. Resample to `336 × 336 = 112,896` points;
2. Rotate around the X axis by `[-144, -108, -72, -36, 0, 36, 72, 108, 144]°`;
3. Render at `1036 × 1036`, resize to `336 × 336`, and record 2D–3D correspondence.

On a headless server, wrap the command with a virtual display:

```bash
xvfb-run -a python multiview_real3d.py --data_path ...
```

**Output layout** (derived by replacing `*_ransac` in the input path):

```
Real3D-rendered-1036-ransac/<class>/
├── train/good/
│   ├── 2d_rendering/<sample>/view_{0..8}.png   # 9 rendered views
│   ├── 2d_gt/<sample>/view_{i}_gt.png
│   ├── 2d_3d_cor/<sample>/view_{i}_cor.npy     # (N, 3): [u, v, visibility]
│   ├── pcd/<sample>.pcd                        # 112,896-point rendered cloud
│   └── gt_pcd/<sample>.pcd
└── test/{good,anomaly}/                        # same structure
```

> The output path is computed with string replacement (`Real3D-AD-PCD_ransac` → `Real3D-rendered-1036-ransac`, and `Anomaly-ShapeNet-v2_ransac/dataset/pcd` → `Anomaly-ShapeNet-rendered-1036-ransac`). The input directory must contain these substrings; edit `process_directory()` if you need a different output location.

#### Optional: 12 views

`multiview_add3view.py` adds views 9–11 at `-126° / -54° / 90°` from the original point clouds. `multiview_add3view_v2.py` adds them to an existing rendered output without rewriting `pcd/`. The evaluation code currently loops over `range(9)`, so using 12 views requires updating that loop.

---

## Training and evaluation

### 1. Configure paths

Edit the paths at the top of the run script, for example `train_eval_3dsae.sh`:

```bash
root="/mnt/d/syl/data/Anomaly-ShapeNet-rendered-1036-ransac"
orig_pcd_base="/mnt/d/lz/data/Anomaly-ShapeNet-v2_ransac/dataset/pcd"
result_dir="./result_all/model_dinov2_vitgaint_reg/anomalyShapeNet-1036-visualize"
```

### 2. Run

```bash
conda activate 3dsae

# Anomaly-ShapeNet-v2 (40 classes)
bash train_eval_3dsae.sh

# Real3D-AD (12 classes)
bash train_eval_3dsae_real3d.sh
```

For each class, `train_eval_3dsae.py` collects normal tokens, trains an SAE, evaluates point-level and object-level metrics, and finally summarizes all classes.

### 3. Main arguments

| Argument | Default | Description |
|---|---|---|
| `--root` | required | Rendered dataset root |
| `--orig_pcd_base` | — | Original point cloud and GT root |
| `--dataset_name` | basename of `root` | Name used in the result folder |
| `--result_dir` | `./result_all` | Result root |
| `--classes` | all | Classes to process |
| `--model` | `dinov2_vitb14` | DINOv2 model name |
| `--device` | `cuda:1` | Device |
| `--shot` | `None` (all) | Training samples per class, e.g. `4` |
| `--batch_size` | 128 | SAE batch size |
| `--dict_size` | model dim × 16 | SAE dictionary size |
| `--top_k` | 16 | Activations kept per sample |
| `--train_epoch` | 150 | SAE training epochs |
| `--layer_idx_list` | `2..9` | DINOv2 layers to fuse; use `22..28` for ViT-G |
| `--fuse` | `mean` | Layer fusion (`mean` / `last` / `cat`) |
| `--agg` | `mean` | Multi-view aggregation (`mean` / `max`) |
| `--top_ratio` | 0.01 | Top ratio for object score |
| `--visualize_2d` | False | Save 2D anomaly heatmaps |
| `--visualize_3d` | False | Save full-cloud score txt for CloudCompare |

### 4. Training details

- One SAE per class: Adam, lr `3e-4`, cosine annealing, 150 epochs, batch 128, gradient clipping at norm 10.
- BatchTopK controls sparsity exactly (top-16 per sample) instead of an L1 penalty.
- A dead-feature auxiliary loss revives inactive dictionary entries.
- The global threshold is the mean of the smallest non-zero activation in the final epoch.

### 5. Outputs

```
result_all/<dataset>_topk16_dict<dict>_<shot>-shot/
├── models/<class>/bs128_dict<...>_topk16_epochs150/
│   ├── sae_model_best.pt
│   ├── sae_model_final.pt
│   ├── global_threshold.json
│   └── logs/                                # TensorBoard
├── eval/
│   ├── 3d_evaluation_results_<class>.json   # point/object AUROC and AUPR
│   ├── 3d_detailed_scores_<class>.npz
│   └── distribution/<class>_object_score_distribution.png
└── summary/
    ├── summary.csv
    └── summary.json                         # per-class metrics and mean
```

---

## Acknowledgements

This implementation builds on [DINOv2](https://github.com/facebookresearch/dinov2), [Open3D](https://www.open3d.org/), and the BatchTopK sparse autoencoder. Thanks to the authors of the Real3D-AD and Anomaly-ShapeNet datasets.
