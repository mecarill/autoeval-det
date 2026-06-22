# Copyright (c) OpenMMLab. All rights reserved.
import torch

from mmdet.core.bbox.iou_calculators import bbox_overlaps


def associated_boxes_and_weights(pre_boxes,
                                 pre_scores,
                                 final_box,
                                 association_ious=None,
                                 association_iou_threshold=0.5,
                                 gamma=1.0,
                                 beta=1.0,
                                 epsilon=1e-8,
                                 use_softmax=False,
                                 tau=0.1):
    """Return associated pre-NMS boxes and PCR association weights."""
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

    boxes, weights, associated, _ = associated_boxes_and_weights(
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


def compactness_empty_features(final_box, large_constant, associated_count):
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
        return compactness_empty_features(final_box, large_constant, 0)

    boxes, weights, associated, _ = associated_boxes_and_weights(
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
        return compactness_empty_features(final_box, large_constant,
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
