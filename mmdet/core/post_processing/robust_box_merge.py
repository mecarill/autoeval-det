# Copyright (c) OpenMMLab. All rights reserved.
import torch

from mmdet.core.bbox.iou_calculators import bbox_overlaps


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


def _associated_boxes_and_weights(pre_boxes,
                                  pre_scores,
                                  final_box,
                                  association_ious=None,
                                  association_iou_threshold=0.5,
                                  gamma=1.0,
                                  beta=1.0,
                                  epsilon=1e-8,
                                  use_softmax=False,
                                  tau=0.1):
    pre_boxes = pre_boxes.reshape(-1, 4)
    pre_scores = pre_scores.reshape(-1).to(dtype=pre_boxes.dtype,
                                           device=pre_boxes.device)
    if association_ious is None:
        association_ious = bbox_overlaps(
            pre_boxes, final_box.unsqueeze(0), mode='iou',
            is_aligned=False, eps=epsilon).reshape(-1)
    else:
        association_ious = association_ious.reshape(-1).to(
            dtype=pre_boxes.dtype, device=pre_boxes.device)

    associated = association_ious >= association_iou_threshold
    if not associated.any():
        empty_weights = pre_scores.new_empty((0, ))
        return pre_boxes[:0], empty_weights, associated, association_ious

    boxes = pre_boxes[associated]
    scores = pre_scores[associated].clamp(min=0)
    ious = association_ious[associated].clamp(min=0)
    if use_softmax:
        score_weights = torch.softmax(scores / max(tau, epsilon), dim=0)
        weights = ious.pow(gamma) * score_weights
    else:
        weights = ious.pow(gamma) * scores.pow(beta)

    weight_sum = weights.sum()
    if weight_sum <= epsilon:
        weights = torch.ones_like(weights)

    return boxes, weights, associated, association_ious


def _normalized_centers(boxes, final_box, epsilon):
    final_wh = (final_box[2:] - final_box[:2]).clamp(min=epsilon)
    centers = (boxes[..., :2] + boxes[..., 2:]) * 0.5
    return centers / final_wh


def distribution_aware_closeness(pre_boxes,
                                 pre_scores,
                                 final_box,
                                 association_ious=None,
                                 association_iou_threshold=0.5,
                                 gamma=1.0,
                                 beta=1.0,
                                 epsilon=1e-8,
                                 epsilon_cov=1e-4,
                                 use_softmax=False,
                                 tau=0.1,
                                 p=2,
                                 large_constant=10.0):
    """Compute distribution-aware center closeness from pre-NMS box clouds.

    Coordinates are normalized by the final box width and height before the
    weighted center mean and covariance are computed.
    """
    final_box = final_box.reshape(4).to(dtype=pre_boxes.dtype,
                                        device=pre_boxes.device)
    zero = final_box.new_tensor(0.)
    if pre_boxes.numel() == 0:
        return dict(
            cc_maha=zero,
            cc_aniso=zero,
            mahalanobis_distance=final_box.new_tensor(float(large_constant)),
            mean_center_offset_x=zero,
            mean_center_offset_y=zero)

    boxes, weights, associated, _ = _associated_boxes_and_weights(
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

    if boxes.numel() == 0:
        return dict(
            cc_maha=zero,
            cc_aniso=zero,
            mahalanobis_distance=final_box.new_tensor(float(large_constant)),
            mean_center_offset_x=zero,
            mean_center_offset_y=zero)

    weight_sum = weights.sum().clamp(min=epsilon)
    centers = _normalized_centers(boxes, final_box, epsilon)
    final_center = _normalized_centers(final_box.unsqueeze(0), final_box,
                                       epsilon)[0]
    mu = (centers * weights[:, None]).sum(dim=0) / weight_sum
    offset = final_center - mu

    cc_aniso = torch.exp(-torch.abs(offset).pow(p).sum())
    euclidean_offset = torch.sqrt(offset.pow(2).sum().clamp(min=0))

    cc_maha = cc_aniso
    mahalanobis_distance = euclidean_offset
    if associated.sum() >= 2:
        diff = centers - mu
        cov = (diff * weights[:, None]).t().matmul(diff) / weight_sum
        cov = cov + torch.eye(
            2, dtype=final_box.dtype, device=final_box.device) * epsilon_cov
        try:
            inv_cov = torch.inverse(cov)
            d2 = offset.unsqueeze(0).matmul(inv_cov).matmul(
                offset.unsqueeze(1)).squeeze().clamp(min=0)
            candidate_cc = torch.exp(-0.5 * d2)
            candidate_distance = torch.sqrt(d2)
            if bool(torch.isfinite(candidate_cc).item()) and bool(
                    torch.isfinite(candidate_distance).item()):
                cc_maha = candidate_cc
                mahalanobis_distance = candidate_distance
        except RuntimeError:
            pass

    return dict(
        cc_maha=cc_maha.clamp(min=0, max=1),
        cc_aniso=cc_aniso.clamp(min=0, max=1),
        mahalanobis_distance=mahalanobis_distance,
        mean_center_offset_x=offset[0],
        mean_center_offset_y=offset[1])


def _weighted_dispersion(values, weights, epsilon):
    weight_sum = weights.sum().clamp(min=epsilon)
    mean = (values * weights[:, None]).sum(dim=0) / weight_sum
    diff = values - mean
    return (weights * diff.pow(2).sum(dim=-1)).sum() / weight_sum


def _compactness_empty_features(final_box, large_constant, associated_count):
    zero = final_box.new_tensor(0.)
    large = final_box.new_tensor(float(large_constant))
    return dict(
        compactness=zero,
        dispersion=large,
        center_dispersion=large,
        scale_dispersion=large,
        area_dispersion=large,
        aspect_dispersion=large,
        effective_sample_size=zero,
        num_associated_pre_nms=final_box.new_tensor(
            associated_count, dtype=torch.long))


def compactness_dispersion(pre_boxes,
                           pre_scores,
                           final_box,
                           association_ious=None,
                           association_iou_threshold=0.5,
                           gamma=1.0,
                           beta=1.0,
                           epsilon=1e-8,
                           use_softmax=False,
                           tau=0.1,
                           tau_disp=1.0,
                           large_constant=10.0):
    """Measure how tightly associated pre-NMS boxes cluster.

    Box centers, sizes, area, and aspect ratio are normalized relative to the
    final post-NMS box so the score is comparable across object scales.
    """
    final_box = final_box.reshape(4).to(dtype=pre_boxes.dtype,
                                        device=pre_boxes.device)
    if pre_boxes.numel() == 0:
        return _compactness_empty_features(final_box, large_constant, 0)

    boxes, weights, associated, _ = _associated_boxes_and_weights(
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

    num_associated = associated.sum()
    if boxes.numel() == 0:
        return _compactness_empty_features(final_box, large_constant,
                                           num_associated)

    zero = final_box.new_tensor(0.)
    one = final_box.new_tensor(1.)
    if boxes.size(0) == 1:
        return dict(
            compactness=one,
            dispersion=zero,
            center_dispersion=zero,
            scale_dispersion=zero,
            area_dispersion=zero,
            aspect_dispersion=zero,
            effective_sample_size=one,
            num_associated_pre_nms=num_associated)

    final_wh = (final_box[2:] - final_box[:2]).clamp(min=epsilon)
    box_wh = (boxes[:, 2:] - boxes[:, :2]).clamp(min=epsilon)
    final_center = (final_box[:2] + final_box[2:]) * 0.5
    box_centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5

    center_offsets = (box_centers - final_center) / final_wh
    scale_offsets = torch.log(box_wh / final_wh)
    z = torch.cat([center_offsets, scale_offsets], dim=1)

    final_area = final_wh.prod().clamp(min=epsilon)
    box_area = box_wh.prod(dim=1).clamp(min=epsilon)
    area_offsets = torch.log(box_area / final_area)

    final_aspect = (final_wh[0] / final_wh[1]).clamp(min=epsilon)
    box_aspect = (box_wh[:, 0] / box_wh[:, 1]).clamp(min=epsilon)
    aspect_offsets = torch.log(box_aspect / final_aspect)

    dispersion = _weighted_dispersion(z, weights, epsilon)
    center_dispersion = _weighted_dispersion(center_offsets, weights, epsilon)
    scale_dispersion = _weighted_dispersion(scale_offsets, weights, epsilon)
    area_dispersion = _weighted_dispersion(area_offsets[:, None], weights,
                                          epsilon)
    aspect_dispersion = _weighted_dispersion(aspect_offsets[:, None], weights,
                                            epsilon)

    compactness = torch.exp(-dispersion / max(tau_disp, epsilon)).clamp(
        min=0, max=1)
    weight_sum = weights.sum()
    effective_sample_size = weight_sum.pow(2) / (
        weights.pow(2).sum() + epsilon)

    return dict(
        compactness=compactness,
        dispersion=dispersion,
        center_dispersion=center_dispersion,
        scale_dispersion=scale_dispersion,
        area_dispersion=area_dispersion,
        aspect_dispersion=aspect_dispersion,
        effective_sample_size=effective_sample_size,
        num_associated_pre_nms=num_associated)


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
            **_compactness_empty_features(final_box, large_constant, 0))

    boxes, weights, associated, association_ious = _associated_boxes_and_weights(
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
            **_compactness_empty_features(final_box, large_constant, 0))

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
