import torch

from ...ops.iou3d_nms import iou3d_nms_utils


def class_agnostic_nms(box_scores, box_preds, nms_config, score_thresh=None):
    selected = torch.zeros(0, dtype=torch.int64, device=box_scores.device)
    selected_scores = torch.zeros(0, dtype=box_scores.dtype, device=box_scores.device)

    if score_thresh is not None:
        valid_scores = box_scores[box_scores >= score_thresh]
        if valid_scores.shape[0] == 0:
            return selected, selected_scores
        expand_times = box_preds.shape[0] // valid_scores.shape[0] + 1
        valid_scores_expanded = valid_scores.repeat(expand_times)[:box_preds.shape[0]]
        new_scores_mask = torch.zeros(box_preds.shape[0], dtype=torch.bool, device=box_scores.device)
        new_scores_mask[:valid_scores_expanded.shape[0]] = valid_scores_expanded >= score_thresh
        box_scores = valid_scores_expanded[new_scores_mask]
        box_preds = box_preds[new_scores_mask]

    if box_scores.shape[0] > 0:
        box_scores_nms, indices = torch.topk(box_scores, k=min(nms_config.NMS_PRE_MAXSIZE, box_scores.shape[0]))
        boxes_for_nms = box_preds[indices]
        keep_idx, selected_scores = getattr(iou3d_nms_utils, nms_config.NMS_TYPE)(
                boxes_for_nms[:, 0:7], box_scores_nms, nms_config.NMS_THRESH,** nms_config
        )
        selected = indices[keep_idx[:nms_config.NMS_POST_MAXSIZE]]

        if score_thresh is not None:
            original_idxs = new_scores_mask.nonzero().view(-1) if 'new_scores_mask' in locals() else torch.arange(box_preds.shape[0], device=box_scores.device)
            if original_idxs.shape[0] > 0 and selected.shape[0] > 0:
                selected = original_idxs[selected[:min(selected.shape[0], original_idxs.shape[0])]]

    return selected, box_scores[selected] if box_scores.shape[0] > 0 else selected_scores


def multi_classes_nms(cls_scores, box_preds, nms_config, score_thresh=None):
    """
    Args:
        cls_scores: (N, num_class)
        box_preds: (N, 7 + C)
        nms_config:
        score_thresh:

    Returns:

    """
    pred_scores, pred_labels, pred_boxes = [], [], []
    for k in range(cls_scores.shape[1]):
        if score_thresh is not None:
            scores_mask = (cls_scores[:, k] >= score_thresh)
            box_scores = cls_scores[scores_mask, k]
            cur_box_preds = box_preds[scores_mask]
        else:
            box_scores = cls_scores[:, k]

        selected = []
        if box_scores.shape[0] > 0:
            box_scores_nms, indices = torch.topk(box_scores, k=min(nms_config.NMS_PRE_MAXSIZE, box_scores.shape[0]))
            boxes_for_nms = cur_box_preds[indices]
            keep_idx, selected_scores = getattr(iou3d_nms_utils, nms_config.NMS_TYPE)(
                    boxes_for_nms[:, 0:7], box_scores_nms, nms_config.NMS_THRESH, **nms_config
            )
            selected = indices[keep_idx[:nms_config.NMS_POST_MAXSIZE]]

        pred_scores.append(box_scores[selected])
        pred_labels.append(box_scores.new_ones(len(selected)).long() * k)
        pred_boxes.append(cur_box_preds[selected])

    pred_scores = torch.cat(pred_scores, dim=0)
    pred_labels = torch.cat(pred_labels, dim=0)
    pred_boxes = torch.cat(pred_boxes, dim=0)

    return pred_scores, pred_labels, pred_boxes


def fast_bev_nms(box_scores, box_preds, nms_config, score_thresh=None):
    src_box_scores = box_scores
    if score_thresh is not None:
        scores_mask = (box_scores >= score_thresh)
        box_scores = box_scores[scores_mask]
        box_preds = box_preds[scores_mask]

    selected = []
    if box_scores.shape[0] > 0:
        box_scores_nms, indices = torch.topk(box_scores, k=min(nms_config.NMS_PRE_MAXSIZE, box_scores.shape[0]))
        boxes_for_nms = box_preds[indices]
        bev_iou = iou3d_nms_utils.boxes_iou3d_gpu(boxes_for_nms, boxes_for_nms)
        bev_iou.triu_(diagonal=1)
        iou_max, _ = torch.max(bev_iou, dim=0)
        selected = indices[iou_max <= nms_config.NMS_THRESH]
        selected = selected[:nms_config.NMS_POST_MAXSIZE]
        # import pdb
        # pdb.set_trace()

    if score_thresh is not None:
        original_idxs = scores_mask.nonzero(as_tuple=False)[:, 0].view(-1)
        selected = original_idxs[selected]
    return selected, src_box_scores[selected]
