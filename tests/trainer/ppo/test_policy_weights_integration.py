"""CPU integration coverage for actor-side policy-weight application."""

from __future__ import annotations

from types import MethodType

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.workers.actor.dp_actor import DataParallelPPOActor


class _RowPolicy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.log_probs = torch.nn.Parameter(torch.zeros(2))


def _actor_config():
    return OmegaConf.create(
        {
            "use_remove_padding": False,
            "use_fused_kernels": False,
            "ulysses_sequence_parallel_size": 1,
            "entropy_from_logits_with_chunking": False,
            "entropy_checkpointing": False,
            "use_torch_compile": False,
            "fsdp_config": {"dtype": "float32"},
            "ppo_mini_batch_size": 2,
            "ppo_micro_batch_size_per_gpu": 2,
            "ppo_epochs": 1,
            "use_dynamic_bsz": False,
            "entropy_coeff": 0.0,
            "loss_agg_mode": "token-mean",
            "use_kl_loss": False,
            "policy_loss": {"loss_mode": "vanilla"},
            "clip_ratio": 0.2,
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.2,
            "clip_ratio_c": 3.0,
            "grad_clip": 100.0,
        }
    )


def _actor_batch() -> DataProto:
    return DataProto(
        batch=TensorDict(
            {
                "input_ids": torch.tensor([[0, 10], [1, 10]]),
                "responses": torch.tensor([[10], [10]]),
                "response_mask": torch.ones(2, 1),
                "attention_mask": torch.ones(2, 2),
                "position_ids": torch.tensor([[0, 1], [0, 1]]),
                "old_log_probs": torch.zeros(2, 1),
                "advantages": torch.ones(2, 1),
                "policy_weights": torch.tensor([[1.0], [0.0]]),
            },
            batch_size=[2],
        ),
        non_tensor_batch={},
        meta_info={"temperature": 1.0},
    )


def test_policy_weights_drive_real_actor_optimizer_update(monkeypatch) -> None:
    """The zero-mass row must remain unchanged through update_policy itself."""
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    module = _RowPolicy()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    actor = DataParallelPPOActor(_actor_config(), module, optimizer)

    def _forward(self, model_inputs, temperature, calculate_entropy=False):
        del temperature, calculate_entropy
        row_ids = model_inputs["input_ids"][:, 0]
        return None, self.actor_module.log_probs[row_ids].unsqueeze(-1)

    actor._forward_micro_batch = MethodType(_forward, actor)
    before = module.log_probs.detach().clone()
    metrics = actor.update_policy(_actor_batch())

    assert module.log_probs.detach()[0].item() != pytest.approx(before[0].item())
    assert module.log_probs.detach()[1].item() == pytest.approx(before[1].item())
    assert "actor/pg_loss" in metrics
    assert callable(core_algos.apply_policy_loss_weights)
