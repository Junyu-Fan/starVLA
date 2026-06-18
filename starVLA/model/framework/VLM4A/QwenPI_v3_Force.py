# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
"""
QwenPI_v3_Force Framework

UniModVLA 2026-06-18:
This is a default-off extension of QwenPI_v3.  It keeps the original
image/language/action path intact and only adds a normalized 6D force/torque
token when the config explicitly selects:

    framework.name = QwenPI_v3_Force
    framework.action_model.force_dim = 6
    datasets.vla_data.include_force = true

The force token is fed to the LayerwiseFM action expert, not to the VLM text
prompt.  That matches the current experimental question: does synchronous
wrench improve the action model while leaving the VLM backbone interface alone?
"""

from typing import List, Tuple

import numpy as np
import torch

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.VLM4A.QwenPI_v3 import Qwen_PI_v3
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils.trainer_tools import resize_images


@FRAMEWORK_REGISTRY.register("QwenPI_v3_Force")
class Qwen_PI_v3_Force(Qwen_PI_v3):
    """QwenPI_v3 plus an optional normalized 6D wrench token for the action head."""

    def _extract_force(self, examples: List[dict]) -> List[np.ndarray] | None:
        force = [example["force"] for example in examples] if "force" in examples[0] else None
        if self.action_model.force_encoder is not None and force is None:
            raise ValueError(
                "QwenPI_v3_Force was configured with action_model.force_dim > 0, "
                "but the batch/request has no `force` field. Set "
                "datasets.vla_data.include_force=true for training and "
                "--args.use-force for LIBERO eval."
            )
        return force

    def _force_to_tensor(
        self,
        force: List[np.ndarray] | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if force is None:
            return None
        force_tensor = torch.tensor(np.array(force), device=device, dtype=dtype)
        if force_tensor.ndim == 2:
            force_tensor = force_tensor[:, None, :]
        if force_tensor.ndim != 3:
            raise ValueError(f"Expected force shape [B, 1, D] or [B, D], got {tuple(force_tensor.shape)}")
        return force_tensor

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """
        Training forward pass.

        Required sample keys:
          - image, lang, action: same as QwenPI_v3
          - force: normalized 6D wrench when action_model.force_dim > 0
        """
        batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        actions = [example["action"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None
        force = self._extract_force(examples)

        # Keep QwenPI_v3's state semantics: if state is present, write it into
        # the instruction and do not also feed it as a numeric action-head token.
        instructions = (
            self.add_discretized_state_to_instruction(instructions, state) if state is not None else instructions
        )
        state = None

        vl_embs_list, backbone_attention_mask = self._encode_vl_hidden_states(batch_images, instructions)
        base_hidden = vl_embs_list[-1]

        with torch.autocast("cuda", dtype=torch.float32):
            actions = torch.tensor(np.array(actions), device=base_hidden.device, dtype=base_hidden.dtype)
            actions_target = actions[:, -self.action_horizon :, :]

            repeated_diffusion_steps = (
                self.config.trainer.get("repeated_diffusion_steps", 16) if self.config and self.config.trainer else 4
            )

            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            vl_embs_list_repeated = [h.repeat(repeated_diffusion_steps, 1, 1) for h in vl_embs_list]
            if backbone_attention_mask is not None:
                backbone_attention_mask = backbone_attention_mask.repeat(repeated_diffusion_steps, 1).to(
                    dtype=torch.bool
                )

            state_repeated = None
            force_tensor = self._force_to_tensor(force, device=base_hidden.device, dtype=base_hidden.dtype)
            force_repeated = (
                force_tensor.repeat(repeated_diffusion_steps, 1, 1) if force_tensor is not None else None
            )

            action_loss = self.action_model(
                vl_embs_list_repeated,
                actions_target_repeated,
                state_repeated,
                force=force_repeated,
                encoder_attention_mask=backbone_attention_mask,
            )

        return {"action_loss": action_loss}

    @torch.inference_mode()
    def predict_action(
        self,
        examples: List[dict] = None,
        **kwargs: str,
    ) -> np.ndarray:
        """Run inference with the same optional force token used during training."""
        batch_images = [to_pil_preserve(example["image"]) for example in examples]
        instructions = [example["lang"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None
        force = self._extract_force(examples)

        instructions = (
            self.add_discretized_state_to_instruction(instructions, state) if state is not None else instructions
        )
        state = None

        train_obs_image_size = getattr(self.config.datasets.vla_data, "obs_image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        vl_embs_list, backbone_attention_mask = self._encode_vl_hidden_states(batch_images, instructions)
        base_hidden = vl_embs_list[-1]
        if backbone_attention_mask is not None:
            backbone_attention_mask = backbone_attention_mask.to(dtype=torch.bool)

        state_tensor = None
        force_tensor = self._force_to_tensor(force, device=base_hidden.device, dtype=base_hidden.dtype)

        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(
                vl_embs_list,
                state_tensor,
                force=force_tensor,
                encoder_attention_mask=backbone_attention_mask,
            )

        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions}
