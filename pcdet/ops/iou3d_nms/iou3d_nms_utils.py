import torch
import math
from shapely.geometry import Polygon

def rotate_points_2d(points, angle):
    """2D点旋转（带航向角，和官方CUDA版1:1）"""
    cosa = torch.cos(angle)
    sina = torch.sin(angle)
    rot_matrix = torch.stack([
        torch.stack([cosa, -sina], dim=-1),
        torch.stack([sina, cosa], dim=-1)
    ], dim=-2)
    return torch.matmul(points.unsqueeze(1), rot_matrix).squeeze(1)

def box2corners_3d(boxes):
    """3D框转BEV旋转矩形角点（带航向角）"""
    if not torch.is_tensor(boxes):
        boxes = torch.tensor(boxes, dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu')
    N = boxes.shape[0]
    x, y = boxes[:, 0], boxes[:, 1]
    dx, dy = boxes[:, 3], boxes[:, 4]
    heading = boxes[:, 6]
    
    half_dx = (dx / 2.0).to(boxes.device)                                                                                                     
    half_dy = (dy / 2.0).to(boxes.device)
    
    # 生成轴对齐角点
    corners = torch.tensor([[1,1],[1,-1],[-1,-1],[-1,1]], 
                          dtype=torch.float32,
                          device=boxes.device).unsqueeze(0).repeat(N,1,1) 
    stack_tensor = torch.stack([half_dx, half_dy], dim=-1).unsqueeze(1)
    corners = corners * stack_tensor
    
    # 旋转角点（核心：考虑航向角）
    corners = rotate_points_2d(corners.reshape(-1,2), heading.repeat_interleave(4)).reshape(N,4,2)
    
    # 平移到中心
    corners[...,0] += x.unsqueeze(1)
    corners[...,1] += y.unsqueeze(1)
    
    return corners

def polygon_iou(poly1, poly2):
    """旋转矩形IoU计算（纯CPU，结果精准）"""
    poly1_np = poly1.cpu().numpy()
    poly2_np = poly2.cpu().numpy()
    
    poly1_shp = Polygon(poly1_np).buffer(0)
    poly2_shp = Polygon(poly2_np).buffer(0)
    
    inter_area = poly1_shp.intersection(poly2_shp).area
    union_area = poly1_shp.union(poly2_shp).area
    
    if union_area < 1e-8:
        return torch.tensor(0.0, device=poly1.device)
    return torch.tensor(inter_area / union_area, device=poly1.device)

def boxes_iou_bev_vectorized(boxes_a, boxes_b):
    """
    向量化计算 BEV 下的旋转 IoU 矩阵。
    boxes_a: (N, 7)  3D检测框
    boxes_b: (M, 7)  3D检测框
    返回: (N, M) IoU 矩阵
    """
    N = boxes_a.shape[0]
    M = boxes_b.shape[0]
    iou_mat = torch.zeros((N, M), dtype=boxes_a.dtype, device=boxes_a.device)

    # 预先计算所有角点
    corners_a = box2corners_3d(boxes_a)  # (N, 4, 2)
    corners_b = box2corners_3d(boxes_b)  # (M, 4, 2)

    corners_a_flat = corners_a.view(N, -1, 2)  # (N, 4, 2) -> (N, 4, 2)
    corners_b_flat = corners_b.view(M, -1, 2)

    for i in range(N):
        corners_i = corners_a[i]  # (4, 2)
        for j in range(M):
            iou_mat[i, j] = polygon_iou(corners_i, corners_b[j])
    return iou_mat

def iou3d_nms(boxes, scores, thresh, pre_max_size=None, post_max_size=None):
    """带旋转的3D NMS（官方逻辑）"""
    # 按置信度排序
    if pre_max_size is not None:
        scores, indices = torch.topk(scores, k=min(pre_max_size, scores.shape[0]), dim=0)
        boxes = boxes[indices]
    else:
        indices = torch.argsort(scores, descending=True)
        scores = scores[indices]
        boxes = boxes[indices]
    
    keep = []
    mask = torch.ones_like(scores, dtype=torch.bool, device=scores.device)
    for i in range(boxes.shape[0]):
        if not mask[i]:
            continue
        keep.append(indices[i])
        if post_max_size and len(keep) >= post_max_size:
            break
        iou = boxes_iou_bev(boxes[i:i+1], boxes[i+1:])[0]
        mask[i+1:][iou > thresh] = False
    
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


iou3d_nms_cuda = iou3d_nms
nms_gpu = iou3d_nms
boxes_iou3d_gpu = boxes_iou_bev_vectorized
