# Copyright 2026 VAGEN contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

from verl.trainer.ppo.core_algos import apply_policy_loss_weights


def test_policy_weights_are_invariant_to_microbatch_partition():
    mask = torch.tensor([[1, 0], [1, 1], [1, 0]], dtype=torch.float32)
    advantages = torch.tensor([[2.0, 0.0], [-1.0, -1.0], [3.0, 0.0]])
    weights = torch.tensor([[0.25, 0.0], [0.125, 0.125], [0.5, 0.0]])
    token_losses = torch.tensor([[1.0, 0.0], [3.0, 3.0], [9.0, 0.0]])
    expected = (token_losses * advantages * mask * weights).sum()

    accumulated = torch.tensor(0.0)
    for partition in [slice(0, 1), slice(1, 3)]:
        local_mask = mask[partition]
        loss_scale = local_mask.shape[0] / mask.shape[0]
        weighted_advantages = apply_policy_loss_weights(
            advantages[partition],
            local_mask,
            weights[partition],
            loss_scale,
        )
        local_loss = (token_losses[partition] * weighted_advantages * local_mask).sum() / local_mask.sum()
        accumulated += local_loss * loss_scale

    assert accumulated.item() == pytest.approx(expected.item())
