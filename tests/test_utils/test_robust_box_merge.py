import torch

from mmdet.core.post_processing import robust_box_merge


def _assert_no_nan(features):
    for value in features.values():
        if torch.is_tensor(value) and value.is_floating_point():
            assert not torch.isnan(value).any()


def test_robust_merge_identical_boxes_matches_final_box():
    final_box = torch.tensor([0., 0., 10., 10.])
    pre_boxes = final_box.repeat(3, 1)
    pre_scores = torch.tensor([0.9, 0.8, 0.7])

    features = robust_box_merge(pre_boxes, pre_scores, final_box)

    assert torch.allclose(features['robust_box'], final_box, atol=1e-5)
    assert torch.allclose(features['robust_iou'], torch.tensor(1.), atol=1e-5)
    assert torch.allclose(features['robust_giou'], torch.tensor(1.), atol=1e-5)
    assert torch.allclose(features['robust_diou'], torch.tensor(1.), atol=1e-5)
    assert features['num_associated'].item() == 3
    _assert_no_nan(features)


def test_weighted_mean_limits_low_confidence_outlier_effect():
    final_box = torch.tensor([0., 0., 10., 10.])
    pre_boxes = torch.tensor([
        [0., 0., 10., 10.],
        [0.5, 0.5, 10.5, 10.5],
        [40., 40., 60., 60.],
    ])
    pre_scores = torch.tensor([0.9, 0.8, 0.001])

    features = robust_box_merge(
        pre_boxes,
        pre_scores,
        final_box,
        association_iou_threshold=0.,
        gamma=0.)

    assert torch.norm(features['robust_box'] - final_box, p=2) < 1.0
    assert features['robust_iou'] > 0.85
    _assert_no_nan(features)


def test_weighted_median_is_less_affected_by_large_outlier_than_mean():
    final_box = torch.tensor([0., 0., 10., 10.])
    pre_boxes = torch.tensor([
        [0., 0., 10., 10.],
        [0., 0., 10., 10.],
        [100., 100., 110., 110.],
    ])
    pre_scores = torch.ones(3)

    mean_features = robust_box_merge(
        pre_boxes,
        pre_scores,
        final_box,
        association_iou_threshold=0.,
        gamma=0.,
        merge_mode='weighted_mean')
    median_features = robust_box_merge(
        pre_boxes,
        pre_scores,
        final_box,
        association_iou_threshold=0.,
        gamma=0.,
        merge_mode='weighted_median')

    mean_error = torch.norm(mean_features['robust_box'] - final_box, p=2)
    median_error = torch.norm(median_features['robust_box'] - final_box, p=2)
    assert median_error < mean_error
    assert torch.allclose(median_features['robust_box'], final_box)
    _assert_no_nan(mean_features)
    _assert_no_nan(median_features)


def test_robust_merge_empty_and_degenerate_inputs_have_no_nans():
    final_box = torch.tensor([5., 5., 5., 5.])
    empty_features = robust_box_merge(
        torch.empty((0, 4)), torch.empty((0, )), final_box)
    degenerate_features = robust_box_merge(
        torch.tensor([[5., 5., 5., 5.], [5., 5., 6., 6.]]),
        torch.tensor([0., 0.]),
        final_box,
        association_iou_threshold=0.)

    assert empty_features['robust_iou'].item() == 0
    assert empty_features['center_l2'].item() == 1
    assert empty_features['scale_diff'].item() == 10
    _assert_no_nan(empty_features)
    _assert_no_nan(degenerate_features)
