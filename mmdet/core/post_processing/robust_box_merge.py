# Copyright (c) OpenMMLab. All rights reserved.
import torch

from mmdet.core.bbox.iou_calculators import bbox_overlaps
from mmdet.core.post_processing.pcr_geometry import (
    associated_boxes_and_weights, compactness_dispersion,
    compactness_empty_features, distribution_aware_closeness)


def _box_area(boxes, eps=1e-8):
    wh = (boxes[..., 2:] - boxes[..., :2]).clamp(min=0)
    return wh[..., 0] * wh[..., 1] + eps


def _aspect_ratio(boxes, eps=1e-8):
    wh = (boxes[..., 2:] - boxes[..., :2]).clamp(min=eps)
    return wh[..., 0] / wh[..., 1]


def _diou_aligned(boxes1, boxes2, eps=1e-8):
    ious = bbox_overlaps(boxes1, boxes2, mode='iou', is_aligned=True, eps=eps)

    center1 = (boxes1[:, :2] + boxes1[:, 2:]) * 0.5
    center2 = (boxes2[:, :2] + boxes2[:, 2:]) * 0.5
    rho2 = ((center1 - center2)**2).sum(dim=-1)

    enclose_lt = torch.min(boxes1[:, :2], boxes2[:, :2])
    enclose_rb = torch.max(boxes1[:, 2:], boxes2[:, 2:])
    c2 = ((enclose_rb - enclose_lt).clamp(min=0)**2).sum(dim=-1) + eps
    return ious - rho2 / c2


def weighted_median(values, weights, eps=1e-8):
    """Coordinate-wise weighted median for boxes.

    Args:
        values (Tensor): Shape (N, D).
        weights (Tensor): Shape (N, ).
        eps (float): Small value for numerical stability.

    Returns:
        Tensor: Shape (D, ).
    """
    if values.numel() == 0:
        return values.new_zeros((values.size(-1), ))

    medians = []
    total_weight = weights.sum().clamp(min=eps)
    cutoff = total_weight * 0.5
    for coord in range(values.size(1)):
        sorted_values, order = values[:, coord].sort()
        sorted_weights = weights[order]
        cum_weights = sorted_weights.cumsum(dim=0)
        median_idx = torch.searchsorted(cum_weights, cutoff, right=False)
        median_idx = median_idx.clamp(max=sorted_values.numel() - 1)
        medians.append(sorted_values[median_idx])
    return torch.stack(medians)


def robust_box_merge(pre_boxes,
                     pre_scores,
                     final_box,
                     association_ious=None,
                     association_iou_threshold=0.5,
                     gamma=1.0,
                     beta=1.0,
                     epsilon=1e-8,
                     merge_mode='weighted_mean',
                     use_softmax=False,
                     tau=0.1,
                     tau_disp=1.0,
                     large_constant=10.0):
    """Build a robust confidence-weighted representative box.

    Args:
        pre_boxes (Tensor): Pre-NMS boxes in xyxy format, shape (N, 4).
        pre_scores (Tensor): Scores for ``pre_boxes``, shape (N, ).
        final_box (Tensor): Final post-NMS box in xyxy format, shape (4, ).
        association_ious (Tensor | None): Optional IoU values between each
            pre-NMS box and ``final_box``, shape (N, ).
        association_iou_threshold (float): Minimum IoU for association.
        gamma (float): Exponent applied to association IoU.
        beta (float): Exponent applied to confidence scores.
        epsilon (float): Small value for numerical stability.
        merge_mode (str): Either ``weighted_mean`` or ``weighted_median``.
        use_softmax (bool): Whether to softmax scores before weighting.
        tau (float): Score softmax temperature.
        tau_disp (float): Dispersion temperature for compactness.
        large_constant (float): Sentinel value for scale/aspect failures.

    Returns:
        dict[str, Tensor]: Robust box and derived geometric features.
    """
    if merge_mode not in ('weighted_mean', 'weighted_median'):
        raise ValueError(f'Unsupported merge_mode: {merge_mode}')

    final_box = final_box.reshape(4).to(dtype=pre_boxes.dtype,
                                        device=pre_boxes.device)
    if pre_boxes.numel() == 0:
        zero = final_box.new_tensor(0.)
        one = final_box.new_tensor(1.)
        large = final_box.new_tensor(float(large_constant))
        return dict(
            robust_box=final_box,
            robust_iou=zero,
            robust_giou=zero,
            robust_diou=zero,
            center_l2=one,
            scale_diff=large,
            aspect_diff=large,
            num_associated=final_box.new_tensor(0, dtype=torch.long),
            cc_maha=zero,
            cc_aniso=zero,
            mahalanobis_distance=large,
            mean_center_offset_x=zero,
            mean_center_offset_y=zero,
            **compactness_empty_features(final_box, large_constant, 0))

    boxes, weights, associated, association_ious = associated_boxes_and_weights(
        pre_boxes,
        pre_scores,
        final_box,
        association_ious=association_ious,
        association_iou_threshold=association_iou_threshold,
        gamma=gamma,
        beta=beta,
        epsilon=epsilon,
        use_softmax=use_softmax,
        tau=tau)
    if not associated.any():
        zero = final_box.new_tensor(0.)
        one = final_box.new_tensor(1.)
        large = final_box.new_tensor(float(large_constant))
        return dict(
            robust_box=final_box,
            robust_iou=zero,
            robust_giou=zero,
            robust_diou=zero,
            center_l2=one,
            scale_diff=large,
            aspect_diff=large,
            num_associated=final_box.new_tensor(0, dtype=torch.long),
            cc_maha=zero,
            cc_aniso=zero,
            mahalanobis_distance=large,
            mean_center_offset_x=zero,
            mean_center_offset_y=zero,
            **compactness_empty_features(final_box, large_constant, 0))

    weight_sum = weights.sum()

    if merge_mode == 'weighted_mean':
        robust_box = (boxes * weights[:, None]).sum(dim=0) / (
            weight_sum + epsilon)
    else:
        robust_box = weighted_median(boxes, weights, epsilon)

    final = final_box.unsqueeze(0)
    robust = robust_box.unsqueeze(0)
    robust_iou = bbox_overlaps(
        final, robust, mode='iou', is_aligned=True, eps=epsilon)[0]
    robust_giou = bbox_overlaps(
        final, robust, mode='giou', is_aligned=True, eps=epsilon)[0]
    robust_diou = _diou_aligned(final, robust, epsilon)[0]

    final_center = (final_box[:2] + final_box[2:]) * 0.5
    robust_center = (robust_box[:2] + robust_box[2:]) * 0.5
    center_distance = torch.norm(final_center - robust_center, p=2)
    final_wh = (final_box[2:] - final_box[:2]).clamp(min=0)
    final_diag = torch.norm(final_wh, p=2).clamp(min=epsilon)
    center_l2 = (center_distance / final_diag).clamp(min=0)

    final_area = _box_area(final)
    robust_area = _box_area(robust)
    scale_diff = torch.abs(torch.log(final_area / robust_area))[0]

    final_aspect = _aspect_ratio(final)
    robust_aspect = _aspect_ratio(robust)
    aspect_diff = torch.abs(torch.log(final_aspect / robust_aspect))[0]

    closeness_features = distribution_aware_closeness(
        pre_boxes,
        pre_scores,
        final_box,
        association_ious=association_ious,
        association_iou_threshold=association_iou_threshold,
        gamma=gamma,
        beta=beta,
        epsilon=epsilon,
        use_softmax=use_softmax,
        tau=tau,
        large_constant=large_constant)
    compactness_features = compactness_dispersion(
        pre_boxes,
        pre_scores,
        final_box,
        association_ious=association_ious,
        association_iou_threshold=association_iou_threshold,
        gamma=gamma,
        beta=beta,
        epsilon=epsilon,
        use_softmax=use_softmax,
        tau=tau,
        tau_disp=tau_disp,
        large_constant=large_constant)

    return dict(
        robust_box=robust_box,
        robust_iou=robust_iou,
        robust_giou=robust_giou,
        robust_diou=robust_diou,
        center_l2=center_l2,
        scale_diff=scale_diff,
        aspect_diff=aspect_diff,
        num_associated=associated.sum(),
        **closeness_features,
        **compactness_features)
