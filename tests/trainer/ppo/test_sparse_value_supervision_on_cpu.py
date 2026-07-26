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
from tensordict import TensorDict

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_value_loss
from verl.workers.critic.dp_critic import _critic_update_batch_keys


def test_optional_value_mask_survives_critic_batch_selection():
    returns = torch.tensor([[-100.0, 2.0]])
    data = DataProto(
        batch=TensorDict(
            {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "responses": torch.tensor([[2, 3]]),
                "response_mask": torch.ones(1, 2),
                "attention_mask": torch.ones(1, 3),
                "position_ids": torch.arange(3).unsqueeze(0),
                "values": torch.zeros(1, 2),
                "returns": returns,
                "value_mask": returns.ne(-100.0).float(),
            },
            batch_size=[1],
        ),
        non_tensor_batch={},
        meta_info={},
    )
    selected = data.select(batch_keys=_critic_update_batch_keys(data))
    effective_mask = selected.batch["response_mask"] * selected.batch["value_mask"]
    predictions = torch.zeros_like(returns, requires_grad=True)
    loss, _ = compute_value_loss(
        vpreds=predictions,
        values=selected.batch["values"],
        returns=returns,
        response_mask=effective_mask,
        cliprange_value=10.0,
        loss_agg_mode="token-mean",
    )
    loss.backward()

    assert predictions.grad[0, 0].item() == pytest.approx(0.0)
    assert abs(predictions.grad[0, 1].item()) > 0

