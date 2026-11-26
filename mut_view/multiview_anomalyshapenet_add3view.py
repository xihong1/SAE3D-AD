import os
import numpy as np
from PIL import Image
from torchvision import transforms
import open3d as o3d
import copy
import cv2
from utils import *


def render_and_save_point_cloud(o3d_pc_r, o3d_pc_gt_r, view_idx, cor_save_path, view_save_path, gt_save_path, point_size):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=1036, height=1036, visible=False)
    vis.add_geometry(o3d_pc_r)

    render_option = vis.get_render_option()
    render_option.background_color = np.asarray([1, 1, 1])
    render_option.light_on = True
    render_option.point_size = point_size
    render_option.mesh_show_back_face = True

    control = vis.get_view_control()
    param = control.convert_to_pinhole_camera_parameters()
    intrinsic = param.intrinsic.intrinsic_matrix
    extrinsic = param.extrinsic
    r = cv2.Rodrigues(extrinsic[:3, :3])[0]
    t = extrinsic[:3, 3:]
    points_2d, _ = cv2.projectPoints(np.asarray(o3d_pc_r.points), r, t, intrinsic, None)
    correspondence = (points_2d[:, 0, :] * 336 / 1036).astype(int).clip(0, 335)
    visibility = compute_visibility_3d_to_2d(np.asarray(o3d_pc_r.points), correspondence, img_shape=(336, 336))
    cor = np.concatenate((correspondence, visibility[:, np.newaxis]), axis=1)
    np.save(f"{cor_save_path}/view_{view_idx}_cor.npy", cor)

    image = vis.capture_screen_float_buffer(do_render=True)
    image = np.asarray(image) * 255
    image = np.clip(image, 0, 255).astype(np.uint8)
    image = Image.fromarray(image)

    post_transform = transforms.Resize((336, 336), interpolation=transforms.InterpolationMode.BICUBIC)
    image = post_transform(image)

    image_path = f"{view_save_path}/view_{view_idx}.png"
    image.save(image_path, dpi=(2000, 2000))
    vis.destroy_window()

    vis_gt = o3d.visualization.Visualizer()
    vis_gt.create_window(width=1036, height=1036, visible=False)
    vis_gt.add_geometry(o3d_pc_gt_r)

    render_option = vis_gt.get_render_option()
    render_option.background_color = np.asarray([0, 0, 0])
    render_option.point_size = 6
    render_option.light_on = False

    gt_image = vis_gt.capture_screen_float_buffer(do_render=True)
    gt_image = np.asarray(gt_image) * 255
    gt_image = np.clip(gt_image, 0, 255).astype(np.uint8)
    gt_image = Image.fromarray(gt_image)
    gt_image = post_transform(gt_image)

    gt_image_path = f"{gt_save_path}/view_{view_idx}_gt.png"
    gt_image.save(gt_image_path, dpi=(2000, 2000))
    vis_gt.destroy_window()


def get_mv_images(pcd_path, gt_pcd_path, point_size, view_save_path, gt_save_path, cor_save_path, file_id):
    """
    直接读取 multiview_anomalyshapenet.py 已经下采样好的 pcd / gt_pcd，
    不重新采样、不重写 pcd，保证与已有 view_0~8 的点云顺序一致。
    """
    o3d_pc = o3d.io.read_point_cloud(pcd_path)
    o3d_pc_gt = o3d.io.read_point_cloud(gt_pcd_path)

    # 与原脚本渲染前一致：估计法向量（KDTree 搜索是确定性的）
    o3d_pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.8, max_nn=30))
    o3d_pc_gt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.8, max_nn=30))

    # 只渲染新增的3个视角（view_0~8 已生成，跳过）
    # 新增3个插值角度: [-126, -54, 90]，视图索引接在已有的 9 个之后
    new_angles = [-126, -54, 90]
    new_view_indices = [9, 10, 11]

    for v_x, view_idx in zip(new_angles, new_view_indices):
        o3d_pc_o = copy.deepcopy(o3d_pc)
        o3d_pc_gt_o = copy.deepcopy(o3d_pc_gt)
        R = o3d_pc.get_rotation_matrix_from_axis_angle([np.radians(v_x), np.radians(0), np.radians(0)])
        o3d_pc_r = o3d_pc_o.rotate(R, center=o3d_pc.get_center())
        o3d_pc_gt_r = o3d_pc_gt_o.rotate(R, center=o3d_pc.get_center())
        render_and_save_point_cloud(o3d_pc_r, o3d_pc_gt_r, view_idx, cor_save_path, view_save_path, gt_save_path, point_size)
        print(f"完成视图 {view_idx} (角度: {v_x}°)")


def process_directory(directory_path, point_size):
    """
    遍历 Anomaly-ShapeNet-rendered-1036-ransac 输出目录：
    只处理每个样本 pcd/ 目录下的点云（跳过 gt_pcd/、2d_rendering/ 等），
    在原有 9 视图旁补渲染 view_9/10/11。
    """
    for root, dirs, files in os.walk(directory_path):
        dirs.sort()
        files.sort()
        # 只处理名为 pcd 的目录，避免把 gt_pcd/ 里的点云也当成输入
        if os.path.basename(root) != "pcd":
            continue
        for file in files:
            if file.endswith(".pcd"):
                pcd_path = os.path.join(root, file)
                file_id = os.path.splitext(file)[0]

                # 样本根目录 = pcd/ 的上一级，例如 .../{cls}/train/good
                sample_dir = os.path.dirname(root)
                gt_pcd_path = os.path.join(sample_dir, "gt_pcd", f"{file_id}.pcd")
                if not os.path.exists(gt_pcd_path):
                    gt_pcd_path = pcd_path  # 兜底：没有 gt_pcd 时用 pcd 本身

                img_save_path = os.path.join(sample_dir, "2d_rendering", file_id)
                gt_save_path = os.path.join(sample_dir, "2d_gt", file_id)
                cor_save_path = os.path.join(sample_dir, "2d_3d_cor", file_id)

                os.makedirs(img_save_path, exist_ok=True)
                os.makedirs(gt_save_path, exist_ok=True)
                os.makedirs(cor_save_path, exist_ok=True)

                get_mv_images(pcd_path, gt_pcd_path, point_size,
                              img_save_path, gt_save_path, cor_save_path, file_id)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser("AnomalyShapeNet Add 3 Views (from rendered output)", add_help=True)
    parser.add_argument("--data_path", type=str,
                        help="path to Anomaly-ShapeNet-rendered-1036-ransac output directory")
    parser.add_argument("--class_name", type=str, default="all",
                        help="specific class to add views to, or 'all' for all classes")
    args = parser.parse_args()

    # AnomalyShapeNet 类别列表
    all_cls_list = [
        'ashtray0', 'bag0', 'bottle0', 'bottle1', 'bottle3',
        'bowl0', 'bowl1', 'bowl2', 'bowl3', 'bowl4', 'bowl5',
        'bucket0', 'bucket1', 'cap0', 'cap3', 'cap4', 'cap5',
        'cup0', 'cup1', 'eraser0', 'headset0', 'headset1',
        'helmet0', 'helmet1', 'helmet2',
        'helmet3', 'jar0',
        'microphone0', 'shelf0', 'tap0', 'tap1',
        'vase0', 'vase1', 'vase2', 'vase3', 'vase4', 'vase5',
        'vase7', 'vase8', 'vase9'
    ]

    if args.class_name == "all":
        cls_list = all_cls_list
        print(f"为所有类别添加3个视图: {len(cls_list)} 个")
    elif args.class_name in all_cls_list:
        cls_list = [args.class_name]
        print(f"为类别添加3个视图: {args.class_name}")
    else:
        print(f"错误: 类别 '{args.class_name}' 不在支持的类别列表中")
        print(f"支持的类别: {all_cls_list}")
        exit(1)

    print(f"数据路径: {args.data_path}")

    for cls in cls_list:
        base_directory = os.path.join(args.data_path, cls)
        if not os.path.exists(base_directory):
            print(f"[跳过] 类别目录不存在: {base_directory}")
            continue
        print(f"\n正在处理类别: {cls}")
        point_size = 12
        for folder in ["train", "test"]:
            directory_path = os.path.join(base_directory, folder)
            if os.path.exists(directory_path):
                print(f"  处理 {folder} 数据...")
                process_directory(directory_path, point_size)
            else:
                print(f"  跳过不存在的目录: {directory_path}")
        print(f"[完成] 类别: {cls}")
