# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import torch

from BackendBench.eval import allclose


def test_allclose_respects_custom_atol():
    expected = torch.tensor([1.0])
    actual = torch.tensor([1.05])

    assert allclose(expected, actual, atol=0.1, rtol=0.0)
    assert not allclose(expected, actual, atol=0.01, rtol=0.0)


def test_allclose_respects_custom_rtol():
    expected = torch.tensor([100.0])
    actual = torch.tensor([100.5])

    assert allclose(expected, actual, atol=0.0, rtol=0.01)
    assert not allclose(expected, actual, atol=0.0, rtol=0.0)
