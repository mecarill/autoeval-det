import torch

from mmdet.core.post_processing import (compactness_dispersion,
                                        distribution_aware_closeness,
                                        robust_box_merge)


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
    assert features['num_associated_pre_nms'].item() == 3
    assert torch.allclose(features['compactness'], torch.tensor(1.), atol=1e-5)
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


def test_distribution_closeness_aligned_center_is_near_one():
    final_box = torch.tensor([0., 0., 10., 10.])
    pre_boxes = final_box.repeat(3, 1)
    pre_scores = torch.tensor([0.9, 0.8, 0.7])

    features = distribution_aware_closeness(pre_boxes, pre_scores, final_box)

    assert torch.allclose(features['cc_maha'], torch.tensor(1.), atol=1e-5)
    assert torch.allclose(features['cc_aniso'], torch.tensor(1.), atol=1e-5)
    assert torch.allclose(
        features['mahalanobis_distance'], torch.tensor(0.), atol=1e-5)
    _assert_no_nan(features)


def test_distribution_closeness_far_center_approaches_zero():
    final_box = torch.tensor([0., 0., 10., 10.])
    pre_boxes = torch.tensor([
        [30., 0., 40., 10.],
        [31., 0., 41., 10.],
        [32., 0., 42., 10.],
    ])
    pre_scores = torch.ones(3)

    features = distribution_aware_closeness(
        pre_boxes,
        pre_scores,
        final_box,
        association_iou_threshold=0.,
        gamma=0.)

    assert features['cc_maha'] < 1e-6
    assert features['mahalanobis_distance'] > 5
    _assert_no_nan(features)


def test_distribution_closeness_penalizes_low_variance_axis_more():
    pre_boxes = torch.tensor([
        [-25., -5., -15., 5.],
        [-5., -5., 5., 5.],
        [15., -5., 25., 5.],
    ])
    pre_scores = torch.ones(3)
    x_shifted_final = torch.tensor([5., -5., 15., 5.])
    y_shifted_final = torch.tensor([-5., 5., 5., 15.])

    x_features = distribution_aware_closeness(
        pre_boxes,
        pre_scores,
        x_shifted_final,
        association_iou_threshold=0.,
        gamma=0.)
    y_features = distribution_aware_closeness(
        pre_boxes,
        pre_scores,
        y_shifted_final,
        association_iou_threshold=0.,
        gamma=0.)

    assert x_features['cc_maha'] > y_features['cc_maha']
    assert x_features['mahalanobis_distance'] < y_features[
        'mahalanobis_distance']
    _assert_no_nan(x_features)
    _assert_no_nan(y_features)


def test_distribution_closeness_edge_cases_have_no_nans():
    final_box = torch.tensor([5., 5., 5., 5.])
    empty_features = distribution_aware_closeness(
        torch.empty((0, 4)), torch.empty((0, )), final_box)
    one_box_features = distribution_aware_closeness(
        torch.tensor([[5., 5., 6., 6.]]),
        torch.tensor([0.]),
        final_box,
        association_iou_threshold=0.)

    assert empty_features['cc_maha'].item() == 0
    assert empty_features['cc_aniso'].item() == 0
    assert one_box_features['cc_maha'].item() == one_box_features[
        'cc_aniso'].item()
    _assert_no_nan(empty_features)
    _assert_no_nan(one_box_features)


def test_compactness_identical_boxes_is_one():
    final_box = torch.tensor([0., 0., 10., 10.])
    pre_boxes = final_box.repeat(3, 1)
    pre_scores = torch.ones(3)

    features = compactness_dispersion(pre_boxes, pre_scores, final_box)

    assert torch.allclose(features['compactness'], torch.tensor(1.), atol=1e-5)
    assert torch.allclose(features['dispersion'], torch.tensor(0.), atol=1e-5)
    assert torch.allclose(
        features['center_dispersion'], torch.tensor(0.), atol=1e-5)
    assert torch.allclose(
        features['scale_dispersion'], torch.tensor(0.), atol=1e-5)
    assert torch.allclose(
        features['area_dispersion'], torch.tensor(0.), atol=1e-5)
    assert torch.allclose(
        features['aspect_dispersion'], torch.tensor(0.), atol=1e-5)
    assert torch.allclose(
        features['effective_sample_size'], torch.tensor(3.), atol=1e-5)
    assert features['num_associated_pre_nms'].item() == 3
    _assert_no_nan(features)


def test_compactness_scattered_boxes_is_lower_than_tight_boxes():
    final_box = torch.tensor([0., 0., 10., 10.])
    tight_boxes = torch.tensor([
        [0., 0., 10., 10.],
        [0.1, 0.1, 10.1, 10.1],
        [-0.1, -0.1, 9.9, 9.9],
    ])
    scattered_boxes = torch.tensor([
        [0., 0., 10., 10.],
        [100., 0., 110., 10.],
        [-100., 0., -90., 10.],
    ])
    pre_scores = torch.ones(3)

    tight_features = compactness_dispersion(
        tight_boxes,
        pre_scores,
        final_box,
        association_iou_threshold=0.,
        gamma=0.)
    scattered_features = compactness_dispersion(
        scattered_boxes,
        pre_scores,
        final_box,
        association_iou_threshold=0.,
        gamma=0.)

    assert tight_features['compactness'] > 0.99
    assert scattered_features['compactness'] < tight_features['compactness']
    assert scattered_features['compactness'] < 1e-6
    _assert_no_nan(tight_features)
    _assert_no_nan(scattered_features)


def test_compactness_limits_low_confidence_outlier_effect():
    final_box = torch.tensor([0., 0., 10., 10.])
    pre_boxes = torch.tensor([
        [0., 0., 10., 10.],
        [0., 0., 10., 10.],
        [100., 100., 110., 110.],
    ])
    pre_scores = torch.tensor([1., 1., 1e-4])

    weighted_features = compactness_dispersion(
        pre_boxes,
        pre_scores,
        final_box,
        association_iou_threshold=0.,
        gamma=0.,
        beta=1.)
    unweighted_features = compactness_dispersion(
        pre_boxes,
        torch.ones(3),
        final_box,
        association_iou_threshold=0.,
        gamma=0.,
        beta=1.)

    assert weighted_features['compactness'] > 0.95
    assert weighted_features['compactness'] > unweighted_features[
        'compactness']
    _assert_no_nan(weighted_features)
    _assert_no_nan(unweighted_features)


def test_compactness_effective_sample_size_tracks_weight_spread():
    final_box = torch.tensor([0., 0., 10., 10.])
    pre_boxes = final_box.repeat(4, 1)

    equal_features = compactness_dispersion(
        pre_boxes, torch.ones(4), final_box)
    dominant_features = compactness_dispersion(
        pre_boxes, torch.tensor([1000., 1., 1., 1.]), final_box)

    assert torch.allclose(
        equal_features['effective_sample_size'], torch.tensor(4.), atol=1e-5)
    assert equal_features['effective_sample_size'] > dominant_features[
        'effective_sample_size']
    assert dominant_features['effective_sample_size'] < 1.1
    _assert_no_nan(equal_features)
    _assert_no_nan(dominant_features)


def test_compactness_empty_and_degenerate_inputs_have_no_nans():
    final_box = torch.tensor([5., 5., 5., 5.])
    empty_features = compactness_dispersion(
        torch.empty((0, 4)), torch.empty((0, )), final_box)
    degenerate_features = compactness_dispersion(
        torch.tensor([[5., 5., 5., 5.], [5., 5., 6., 6.]]),
        torch.tensor([0., 0.]),
        final_box,
        association_iou_threshold=0.)

    assert empty_features['compactness'].item() == 0
    assert empty_features['dispersion'].item() == 10
    assert empty_features['effective_sample_size'].item() == 0
    assert empty_features['num_associated_pre_nms'].item() == 0
    assert 0 <= degenerate_features['compactness'].item() <= 1
    _assert_no_nan(empty_features)
    _assert_no_nan(degenerate_features)
