"""JEPA Model Implementation"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from einops import rearrange
from torch import nn

def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v


def _run_encoder(encoder, x):
    if x.ndim >= 4:
        return encoder(x, interpolate_pos_encoding=True)
    return encoder(x)


def _split_encoder_output(
    encoder_output,
    allow_cls_token: bool = True,
) -> torch.Tensor:
    hidden = (
        encoder_output.last_hidden_state
        if hasattr(encoder_output, "last_hidden_state")
        else encoder_output
    )

    if hidden.ndim == 2:
        return hidden
    if hidden.ndim == 3 and allow_cls_token:
        return hidden[:, 0]

    if hidden.ndim == 3:
        raise ValueError(
            "Chunked temporal encoder inputs must be collapsed by the encoder "
            "to rank-2 shape (B*T, D); got rank-3 output "
            f"with shape {tuple(hidden.shape)}"
        )

    raise ValueError(
        "Encoder output must be rank-2 or rank-3, "
        f"got shape {tuple(hidden.shape)}"
    )


class ProjectedEncoder(nn.Module):
    """Encoder followed by its projection head."""

    def __init__(self, encoder, projector=None, encode_chunk_size: int | None = None):
        super().__init__()
        self.encoder = encoder
        self.projector = projector or nn.Identity()
        self.encode_chunk_size = (
            None if encode_chunk_size is None or int(encode_chunk_size) <= 0 else int(encode_chunk_size)
        )

    def _encode_backbone(self, x, *, allow_cls_token: bool = True):
        output = _run_encoder(self.encoder, x)
        return _split_encoder_output(output, allow_cls_token=allow_cls_token)

    def forward(self, x, *, allow_cls_token: bool = True):
        hidden = self._encode_backbone(x, allow_cls_token=allow_cls_token)
        return self.projector(hidden)

    def _encode_backbone_chunked(
        self,
        raw_flat: torch.Tensor,
        valid_indices: torch.Tensor | None,
        *,
        allow_cls_token: bool,
        chunk_size: int,
    ) -> torch.Tensor:
        n_valid = raw_flat.size(0) if valid_indices is None else int(valid_indices.numel())
        use_ckpt = bool(self.training and torch.is_grad_enabled())
        chunks = []
        for start in range(0, n_valid, chunk_size):
            end = min(start + chunk_size, n_valid)
            idx_c = None if valid_indices is None else valid_indices[start:end]

            def _run_chunk(rf, ic, s=start, e=end):
                x_c = rf[s:e].float() if ic is None else rf.index_select(0, ic).float()
                return self._encode_backbone(x_c, allow_cls_token=allow_cls_token)

            if use_ckpt:
                h_c = grad_checkpoint(_run_chunk, raw_flat, idx_c, use_reentrant=False)
            else:
                h_c = _run_chunk(raw_flat, idx_c)
            chunks.append(h_c)
        return torch.cat(chunks, dim=0)

    def _forward_bn_safe(self, x: torch.Tensor, *, allow_cls_token: bool = True) -> torch.Tensor:
        if x.size(0) != 1:
            return self(x, allow_cls_token=allow_cls_token)
        bn_states = [
            (m, m.training)
            for m in self.modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training
        ]
        if not bn_states:
            return self(x, allow_cls_token=allow_cls_token)
        try:
            for m, _ in bn_states:
                m.eval()
            return self(x, allow_cls_token=allow_cls_token)
        finally:
            for m, was_tr in bn_states:
                m.train(was_tr)

    def encode_info(
        self,
        info,
        *,
        key: str,
        allow_cls_token: bool = True,
        valid_mask: torch.Tensor | None = None,
    ):
        raw = info[key]
        chunk_size = getattr(self, "encode_chunk_size", None)
        can_chunk = chunk_size is not None and int(chunk_size) > 0 and raw.ndim >= 5

        if valid_mask is None:
            if can_chunk and raw.size(0) * raw.size(1) > int(chunk_size):
                raw_flat = raw.reshape(-1, *raw.shape[2:])
                hidden = self._encode_backbone_chunked(
                    raw_flat, None, allow_cls_token=allow_cls_token, chunk_size=int(chunk_size)
                )
                return {"embed": self.projector(hidden)}
            x = rearrange(raw.float(), "b t ... -> (b t) ...")
            return {"embed": self._forward_bn_safe(x, allow_cls_token=allow_cls_token)}

        vm = valid_mask.to(device=raw.device, dtype=torch.bool)
        if bool(vm.all().item()):
            if can_chunk and raw.size(0) * raw.size(1) > int(chunk_size):
                raw_flat = raw.reshape(-1, *raw.shape[2:])
                hidden = self._encode_backbone_chunked(
                    raw_flat, None, allow_cls_token=allow_cls_token, chunk_size=int(chunk_size)
                )
                return {"embed": self.projector(hidden)}
            x = rearrange(raw.float(), "b t ... -> (b t) ...")
            return {"embed": self._forward_bn_safe(x, allow_cls_token=allow_cls_token)}

        B, T = vm.shape
        valid_indices = vm.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        n_valid = int(valid_indices.numel())
        if n_valid == 0:
            # Degenerate all-padded sequence: run a single dummy frame with 0 weight to get dim
            sample = self._forward_bn_safe(
                raw[:1, :1].reshape(1, *raw.shape[2:]).float(), allow_cls_token=allow_cls_token
            )
            out = sample.new_zeros((B, T, *sample.shape[1:])) + sample.sum() * 0.0
            return {"embed": out.reshape(B * T, *sample.shape[1:])}

        if can_chunk and n_valid > int(chunk_size):
            raw_flat = raw.reshape(-1, *raw.shape[2:])
            hidden_valid = self._encode_backbone_chunked(
                raw_flat,
                valid_indices,
                allow_cls_token=allow_cls_token,
                chunk_size=int(chunk_size),
            )
            emb_valid = self.projector(hidden_valid)
        else:
            x_valid = raw[vm].float()
            emb_valid = self._forward_bn_safe(x_valid, allow_cls_token=allow_cls_token)
        full = emb_valid.new_zeros((B, T, *emb_valid.shape[1:]))
        full[vm] = emb_valid
        return {"embed": full.reshape(B * T, *emb_valid.shape[1:])}


class FusionEncoder(nn.Module):
    """Encode pixel/proprio streams and fuse them into the model embedding."""

    def __init__(
        self,
        pixel_encoder,
        proprio_encoder,
        projector=None,
        proprio_key: str = "proprio",
    ):
        super().__init__()
        self.pixel_encoder = pixel_encoder
        self.proprio_encoder = proprio_encoder
        self.projector = projector or nn.Identity()
        self.proprio_key = proprio_key

    def encode_info(
        self,
        info,
        *,
        key: str,
        allow_cls_token: bool = True,
        valid_mask: torch.Tensor | None = None,
    ):
        if self.proprio_key not in info:
            raise KeyError(
                "FusionEncoder requires a proprio stream, but "
                f"'{self.proprio_key}' is missing from input"
            )

        pixel_embed = self.pixel_encoder.encode_info(
            info,
            key=key,
            allow_cls_token=allow_cls_token,
            valid_mask=valid_mask,
        )["embed"]
        proprio_embed = self.proprio_encoder.encode_info(
            info,
            key=self.proprio_key,
            allow_cls_token=allow_cls_token,
            valid_mask=valid_mask,
        )["embed"]
        fused = torch.cat([pixel_embed, proprio_embed], dim=-1)
        if valid_mask is None:
            embed = self.projector(fused)
        else:
            vm_flat = valid_mask.to(device=fused.device, dtype=torch.bool).reshape(-1)
            if bool(vm_flat.all().item()):
                embed = self.projector(fused)
            else:
                n_valid = int(vm_flat.sum().item())
                if n_valid == 0:
                    sample = self.projector(fused[:1])
                    embed = fused.new_zeros((fused.size(0), sample.size(-1))) + sample.sum() * 0.0
                else:
                    valid_fused = fused[vm_flat]
                    if n_valid == 1:
                        bn_states = [
                            (m, m.training)
                            for m in self.projector.modules()
                            if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training
                        ]
                        if bn_states:
                            try:
                                for m, _ in bn_states:
                                    m.eval()
                                proj_valid = self.projector(valid_fused)
                            finally:
                                for m, was_tr in bn_states:
                                    m.train(was_tr)
                        else:
                            proj_valid = self.projector(valid_fused)
                    else:
                        proj_valid = self.projector(valid_fused)
                    embed = proj_valid.new_zeros((fused.size(0), proj_valid.size(-1)))
                    embed[vm_flat] = proj_valid
        return {
            "embed": embed,
            "pixel_embed": pixel_embed,
            "proprio_embed": proprio_embed,
        }


class ProjectedPredictor(nn.Module):
    """Predictor followed by its projection head."""

    def __init__(self, predictor, projector=None):
        super().__init__()
        self.predictor = predictor
        self.projector = projector or nn.Identity()

    def forward(self, emb, act_emb, attn_mask=None, valid_mask=None):
        if attn_mask is not None:
            preds = self.predictor(emb, act_emb, attn_mask=attn_mask)
        else:
            preds = self.predictor(emb, act_emb)
        if valid_mask is None:
            proj = self.projector(rearrange(preds, "b t d -> (b t) d"))
            return rearrange(proj, "(b t) ... -> b t ...", b=emb.size(0))

        vm = valid_mask.to(device=preds.device, dtype=torch.bool)
        if bool(vm.all().item()):
            proj = self.projector(rearrange(preds, "b t d -> (b t) d"))
            return rearrange(proj, "(b t) ... -> b t ...", b=emb.size(0))

        B, T = vm.shape
        valid_preds = preds[vm]
        n_valid = int(valid_preds.size(0))
        if n_valid == 0:
            out_dim = emb.size(-1)
            dummy = preds.sum() * 0.0
            for p in self.projector.parameters():
                if p.requires_grad:
                    dummy = dummy + p.sum() * 0.0
            return preds.new_zeros((B, T, out_dim)) + dummy

        if n_valid == 1:
            bn_states = [
                (m, m.training)
                for m in self.projector.modules()
                if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training
            ]
            if bn_states:
                try:
                    for m, _ in bn_states:
                        m.eval()
                    proj_valid = self.projector(valid_preds)
                finally:
                    for m, was_tr in bn_states:
                        m.train(was_tr)
            else:
                proj_valid = self.projector(valid_preds)
        else:
            proj_valid = self.projector(valid_preds)

        full = proj_valid.new_zeros((B, T, *proj_valid.shape[1:]))
        full[vm] = proj_valid
        return full


class JEPA(nn.Module):
    def __init__(
        self,
        encoder,
        predictor,
        action_embed,
        action_encoder=None,
        level:int=1,
        action_queue_size: int = 0,
        action_queue_dim: int | None = None,
        temporal_stride: int = 1,
        temporal_window_size: int = 1,
        target_length: int | None = None,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_embed = action_embed
        self.action_encoder = action_encoder or nn.Identity()
        self.level = level
        self.temporal_stride = int(temporal_stride)
        self.temporal_window_size = int(temporal_window_size)
        self.target_length = None if target_length is None else int(target_length)
        if action_queue_dim is None and action_encoder is not None:
            action_queue_dim = getattr(action_encoder, "output_dim", None)
        self.configure_action_queue(action_queue_size, action_dim=action_queue_dim)

    def _state_windows(
        self,
        x: torch.Tensor,
        starts: torch.Tensor,
        window_size: int,
    ) -> torch.Tensor:
        """Subsample or chunk a time sequence using full state windows only."""
        if window_size == 1:
            return x.index_select(1, starts)

        offsets = torch.arange(window_size, device=x.device)
        indices = starts[:, None] + offsets[None, :]
        flat = indices.reshape(-1)
        chunks = x.index_select(1, flat)
        return chunks.reshape(x.size(0), starts.numel(), window_size, *x.shape[2:])

    def _action_windows(
        self,
        x: torch.Tensor,
        starts: torch.Tensor,
        state_window_size: int,
        stride: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Chunk actions with zero padding.

        The first action in chunk T aligns with the last state in chunk T.
        The returned mask is True for padded positions.
        """
        seq_len = x.size(1)
        action_starts = starts + state_window_size - 1
        offsets = torch.arange(stride, device=x.device)
        indices = action_starts[:, None] + offsets[None, :]
        valid = indices < seq_len
        padding_mask = ~valid
        indices = indices.clamp(max=seq_len - 1)

        flat = indices.reshape(-1)
        chunks = x.index_select(1, flat)
        chunks = chunks.reshape(x.size(0), starts.numel(), stride, *x.shape[2:])

        valid = valid.unsqueeze(0)
        while valid.ndim < chunks.ndim:
            valid = valid.unsqueeze(-1)
        mask = padding_mask.unsqueeze(0).expand(x.size(0), -1, -1)
        return chunks * valid.to(dtype=chunks.dtype), mask

    def _chunk_temporal_info(
        self,
        info: dict,
        key: str,
        stride: int,
        window_size: int,
    ) -> dict:
        stride = int(stride)
        window_size = int(window_size)
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")

        if key not in info:
            raise KeyError(f"Input key '{key}' not found in info")

        ref = info[key]
        if not torch.is_tensor(ref) or ref.ndim < 3:
            raise ValueError(
                f"Expected '{key}' to be a tensor with shape (B, T, ...), "
                f"got {type(ref)} with shape {getattr(ref, 'shape', None)}"
            )

        seq_len = ref.size(1)
        if seq_len < window_size:
            raise ValueError(
                f"Sequence length {seq_len} is shorter than window_size={window_size}"
            )
        starts = torch.arange(0, seq_len - window_size + 1, stride, device=ref.device)
        chunked = dict(info)

        for info_key, value in info.items():
            if not torch.is_tensor(value) or value.ndim < 3:
                continue
            if value.size(0) != ref.size(0) or value.size(1) != seq_len:
                continue

            if info_key == "action":
                action_chunks, action_mask = self._action_windows(
                    value,
                    starts=starts,
                    state_window_size=window_size,
                    stride=stride,
                )
                chunked[info_key] = action_chunks
                chunked["action_mask"] = action_mask
            elif not info_key.startswith("action"):
                chunked[info_key] = self._state_windows(
                    value,
                    starts=starts,
                    window_size=window_size,
                )

        valid_mask_in = info.get("valid_mask", None)
        if torch.is_tensor(valid_mask_in) and valid_mask_in.ndim == 2 and valid_mask_in.size(1) == seq_len:
            vm = valid_mask_in.to(device=ref.device, dtype=torch.bool)
            if window_size == 1:
                chunked["valid_mask"] = vm.index_select(1, starts)
            else:
                vm_win = self._state_windows(
                    vm.unsqueeze(-1), starts=starts, window_size=window_size
                ).squeeze(-1)
                chunked["valid_mask"] = vm_win.all(dim=-1)

            if "action_mask" in chunked:
                # Mark actions outside the clip's valid prefix as padded as well
                action_starts = starts + window_size - 1
                offsets = torch.arange(stride, device=ref.device)
                indices = (action_starts[:, None] + offsets[None, :]).clamp(max=seq_len - 1)
                # Transition t -> t+1 is valid when both frame t and t+1 are valid
                act_step_valid = vm[:, :-1] & vm[:, 1:]
                act_step_valid = F.pad(act_step_valid, (0, 1), value=False)
                act_valid_win = act_step_valid[:, indices]  # (B, num_starts, stride)
                chunked["action_mask"] = chunked["action_mask"] | (~act_valid_win)

        return chunked

    def configure_action_queue(
        self, queue_size: int = 0, action_dim: int | None = None
    ) -> None:
        """Configure pre-allocated fixed-shape empirical ring buffers (DDP & strict-ckpt safe).

        Stores:
            latent_action_queue: (queue_size, action_dim) macro-actions
            duration_queue: (queue_size,) chunk durations
            queue_len: scalar int64 count of valid entries in [0, queue_size]
            queue_ptr: scalar int64 ring write pointer
        """
        queue_size = int(queue_size)
        self.action_queue_size = queue_size
        self.action_queue_dim = None if action_dim is None else int(action_dim)
        if queue_size == 0:
            self.latent_action_queue = None
            self.duration_queue = None
            self.queue_len = None
            self.queue_ptr = None
            return

        if self.action_queue_dim is not None and self.action_queue_dim > 0:
            act_buf = torch.zeros(queue_size, self.action_queue_dim, dtype=torch.float32)
        else:
            act_buf = torch.empty(0, 0, dtype=torch.float32)
        dur_buf = torch.ones(queue_size, dtype=torch.float32) * float(self.temporal_stride)
        len_buf = torch.zeros((), dtype=torch.long)
        ptr_buf = torch.zeros((), dtype=torch.long)

        for name, tensor in (
            ("latent_action_queue", act_buf),
            ("duration_queue", dur_buf),
            ("queue_len", len_buf),
            ("queue_ptr", ptr_buf),
        ):
            if name not in self._buffers:
                self.register_buffer(name, tensor, persistent=True)
            else:
                self._buffers[name] = tensor

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Support loading both pre-allocated fixed-shape NadiJEPA checkpoints and legacy
        # upstream H-JEPA checkpoints (which only saved variable-length `latent_action_queue`).
        act_key = prefix + "latent_action_queue"
        len_key = prefix + "queue_len"
        ptr_key = prefix + "queue_ptr"
        dur_key = prefix + "duration_queue"

        if act_key in state_dict and "latent_action_queue" in self._buffers:
            saved = state_dict[act_key]
            if len_key not in state_dict:
                # Legacy checkpoint: populate fixed buffer or resize cleanly
                if (
                    self.action_queue_size > 0
                    and saved.ndim == 2
                    and saved.size(0) <= self.action_queue_size
                    and saved.numel() > 0
                ):
                    n = int(saved.size(0))
                    full = saved.new_zeros((self.action_queue_size, saved.size(1)))
                    full[:n] = saved
                    state_dict[act_key] = full
                    state_dict[len_key] = torch.tensor(n, dtype=torch.long, device=saved.device)
                    state_dict[ptr_key] = torch.tensor(
                        n % self.action_queue_size, dtype=torch.long, device=saved.device
                    )
                    if dur_key not in state_dict and "duration_queue" in self._buffers:
                        state_dict[dur_key] = torch.full(
                            (self.action_queue_size,),
                            float(self.temporal_stride),
                            dtype=torch.float32,
                            device=saved.device,
                        )
                    self._buffers["latent_action_queue"] = full.new_empty(full.shape)
                else:
                    self._buffers["latent_action_queue"] = saved.new_empty(saved.shape)
            else:
                if self._buffers["latent_action_queue"].shape != saved.shape:
                    self._buffers["latent_action_queue"] = saved.new_empty(saved.shape)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def _update_latent_action_queue(
        self,
        latent_actions: torch.Tensor,
        durations: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        """Update fixed-shape ring buffers in-place (DDP broadcast_buffers safe).

        Args:
            latent_actions: (B, T, A_emb) or (N, A_emb)
            durations: Optional (B, T) or (N,) chunk spans in level-(l-1) steps
            valid_mask: Optional bool mask matching latent_actions.shape[:-1]
        """
        if not self.training or self.action_queue_size <= 0:
            return

        if latent_actions.ndim == 3:
            if valid_mask is not None:
                m = valid_mask.to(device=latent_actions.device, dtype=torch.bool)
                samples = latent_actions[m].detach().float()
                dur_samples = (
                    durations[m].detach().float()
                    if durations is not None
                    else torch.full(
                        (samples.size(0),),
                        float(self.temporal_stride),
                        device=samples.device,
                        dtype=torch.float32,
                    )
                )
            else:
                samples = latent_actions[:, 0].detach().float()
                dur_samples = (
                    durations[:, 0].detach().float()
                    if durations is not None
                    else torch.full(
                        (samples.size(0),),
                        float(self.temporal_stride),
                        device=samples.device,
                        dtype=torch.float32,
                    )
                )
        elif latent_actions.ndim == 2:
            samples = latent_actions.detach().float()
            dur_samples = (
                durations.detach().float()
                if durations is not None
                else torch.full(
                    (samples.size(0),),
                    float(self.temporal_stride),
                    device=samples.device,
                    dtype=torch.float32,
                )
            )
        else:
            raise ValueError(f"Expected 2D or 3D latent_actions, got {tuple(latent_actions.shape)}")

        n_new = int(samples.size(0))
        if n_new == 0:
            return

        queue_size = int(self.action_queue_size)
        if self.latent_action_queue.numel() == 0:
            self._buffers["latent_action_queue"] = torch.zeros(
                queue_size, samples.size(-1), device=samples.device, dtype=torch.float32
            )
            self._buffers["duration_queue"] = torch.full(
                (queue_size,), float(self.temporal_stride), device=samples.device, dtype=torch.float32
            )
            self._buffers["queue_len"] = torch.zeros((), device=samples.device, dtype=torch.long)
            self._buffers["queue_ptr"] = torch.zeros((), device=samples.device, dtype=torch.long)

        if n_new >= queue_size:
            samples = samples[-queue_size:]
            dur_samples = dur_samples[-queue_size:]
            self.latent_action_queue.copy_(samples.to(self.latent_action_queue.dtype))
            self.duration_queue.copy_(dur_samples.to(self.duration_queue.dtype))
            self.queue_ptr.zero_()
            self.queue_len.fill_(queue_size)
            return

        ptr = int(self.queue_ptr.item())
        end = ptr + n_new
        if end <= queue_size:
            self.latent_action_queue[ptr:end].copy_(samples.to(self.latent_action_queue.dtype))
            self.duration_queue[ptr:end].copy_(dur_samples.to(self.duration_queue.dtype))
        else:
            first = queue_size - ptr
            self.latent_action_queue[ptr:].copy_(samples[:first].to(self.latent_action_queue.dtype))
            self.latent_action_queue[: n_new - first].copy_(
                samples[first:].to(self.latent_action_queue.dtype)
            )
            self.duration_queue[ptr:].copy_(dur_samples[:first].to(self.duration_queue.dtype))
            self.duration_queue[: n_new - first].copy_(
                dur_samples[first:].to(self.duration_queue.dtype)
            )
        self.queue_ptr.fill_(end % queue_size)
        new_len = min(queue_size, int(self.queue_len.item()) + n_new)
        self.queue_len.fill_(new_len)

    def get_latent_action_queue(self) -> torch.Tensor | None:
        """Return valid macro-action samples from the ring buffer, or None if disabled/empty."""
        queue = getattr(self, "latent_action_queue", None)
        if not torch.is_tensor(queue) or queue.numel() == 0:
            return None
        q_len = getattr(self, "queue_len", None)
        if torch.is_tensor(q_len):
            n = int(q_len.item())
            if n <= 0:
                return None
            return queue[:n]
        return queue

    def get_duration_queue(self) -> torch.Tensor | None:
        """Return valid chunk durations from the ring buffer, or None if disabled/empty."""
        queue = getattr(self, "duration_queue", None)
        if not torch.is_tensor(queue) or queue.numel() == 0:
            return None
        q_len = getattr(self, "queue_len", None)
        if torch.is_tensor(q_len):
            n = int(q_len.item())
            if n <= 0:
                return None
            return queue[:n]
        return queue

    def encode(
        self,
        info,
        key="pixels",
        temporal_stride: int | None = None,
        chunk_temporal_inputs: bool = False,
    ):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """
        chunked_state_input = False
        if chunk_temporal_inputs:
            if temporal_stride is None:
                temporal_stride = getattr(self, "temporal_stride", 1)
            temporal_window_size = getattr(self, "temporal_window_size", 1)
            chunked_state_input = int(temporal_window_size) > 1

            info = self._chunk_temporal_info(
                info,
                key=key,
                stride=temporal_stride,
                window_size=temporal_window_size,
            )

        B = info[key].size(0)
        valid_mask = info.get("valid_mask", None)
        encoder_outputs = self.encoder.encode_info(
            info,
            key=key,
            allow_cls_token=not chunked_state_input,
            valid_mask=valid_mask,
        )
        for output_key, value in encoder_outputs.items():
            info[f"{output_key}_0"] = rearrange(
                value,
                "(b t) ... -> b t ...",
                b=B,
            )

        if "action" in info:
            action_mask = info.get("action_mask")
            if action_mask is None:
                latent_actions = self.action_encoder(info["action"])
            else:
                latent_actions = self.action_encoder(info["action"], action_mask)
            queue_valid_mask = None
            if valid_mask is not None and latent_actions.ndim == 3:
                vm = valid_mask.to(device=latent_actions.device, dtype=torch.bool)
                if vm.size(1) == latent_actions.size(1):
                    if vm.size(1) >= 2:
                        queue_valid_mask = F.pad(vm[:, :-1] & vm[:, 1:], (0, 1), value=False)
                    else:
                        queue_valid_mask = torch.zeros_like(vm)
                    if action_mask is not None and action_mask.ndim == 3:
                        queue_valid_mask = queue_valid_mask & (~action_mask.any(dim=-1))
            self._update_latent_action_queue(latent_actions, valid_mask=queue_valid_mask)
            action_emb = self.action_embed(latent_actions)
            if valid_mask is not None and action_emb.size(1) == valid_mask.size(1):
                action_emb = action_emb * valid_mask.to(
                    device=action_emb.device, dtype=action_emb.dtype
                ).unsqueeze(-1)
            info["action_0"] = action_emb

        return info

    def predict(self, emb, act_emb, attn_mask=None, valid_mask=None):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        attn_mask: Optional boolean causal+padding mask (B, 1, T, T)
        valid_mask: Optional boolean mask (B, T) filtering projector BatchNorm1d inputs
        """
        if valid_mask is not None and isinstance(self.predictor, ProjectedPredictor):
            return self.predictor(emb, act_emb, attn_mask=attn_mask, valid_mask=valid_mask)
        if attn_mask is not None:
            return self.predictor(emb, act_emb, attn_mask=attn_mask)
        return self.predictor(emb, act_emb)

    def parallel_unroll(self, emb, act_emb, nsteps):
        """nsteps passes over the band: each pass predicts frames 1..T-1 from the previous pass (the
        encoder band on pass 0, detached after), with ground-truth frame 0 re-injected on the left.
        Returns every pass stacked: (nsteps, B, T, D), aligned with emb.
        """
        T = emb.size(1) - 1
        pred_input = emb[:, :T]
        passes = []
        for _ in range(nsteps):
            predicted = torch.cat([emb[:, :1], self.predict(pred_input, act_emb[:, :T])], dim=1)
            passes.append(predicted)
            pred_input = torch.cat([emb[:, :1], predicted[:, 1:T].detach()], dim=1)
        return torch.stack(passes)

    def rollout(self, info, action_sequence, history_size: int | None = None):
        """Rollout the model given an initial info dict and action sequence."""

        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        if "embed_0" not in _init:
            with torch.no_grad():
                _init = self.encode(_init)
        emb = info["embed_0"] = _init["embed_0"].unsqueeze(1).expand(B, S, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        if history_size is None:
            pred_mod = getattr(self.predictor, "predictor", self.predictor)
            if bool(getattr(pred_mod, "use_rope", False)):
                HS = int(getattr(pred_mod, "max_seq_len", 32))
            else:
                HS = 1
        else:
            HS = int(history_size)
        for t in range(n_steps):
            act_emb = self.action_embed(act)
            emb_trunc = emb[:, -HS:]  # (BS, HS, D)
            act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
            pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D)

            next_act = act_future[:, t : t + 1, :]  # (BS, 1, action_dim)
            act = torch.cat([act, next_act], dim=1)  # (BS, T+1, action_dim)

        # predict the last state
        act_emb = self.action_embed(act)  # (BS, T, A_emb)
        emb_trunc = emb[:, -HS:]  # (BS, HS, D)
        act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
        pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
        emb = torch.cat([emb, pred_emb], dim=1)

        pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_embed_0"] = pred_rollout

        return info

    def criterion(self, info_dict: dict):
        """Planning cost: MSE between the last cost_last_n predicted embeddings and the goal."""
        pred_emb = info_dict["predicted_embed_0"][:, :, 1:, :]
        cost_last_n = max(1, int(info_dict.get("cost_last_n", 1)))
        cost_window = min(cost_last_n, pred_emb.shape[-2])

        pred_emb = pred_emb[:, :, -cost_window:, :]
        goal_emb = info_dict["goal_embed_0"].expand_as(pred_emb).detach()
        cost = F.mse_loss(pred_emb, goal_emb, reduction="none")

        intermediate_weight = float(info_dict.get("intermediate_cost_weight", 1.0))
        if intermediate_weight != 1.0 and cost.shape[2] > 1:
            weights = cost.new_ones(cost.shape[2])
            weights[:-1] = intermediate_weight
            cost = cost * weights.view(1, 1, -1, 1)

        return cost.sum(dim=tuple(range(2, cost.ndim)))

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        if "goal_embed_0" not in info_dict:
            assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        if "goal_embed_0" not in info_dict:
            _goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
            _goal["pixels"] = _goal["goal"]

            for k in info_dict:
                if k.startswith("goal_"):
                    _goal[k[len("goal_") :]] = _goal.pop(k)

            _goal.pop("action")
            with torch.no_grad():
                _goal = self.encode(_goal)

            # keep the sample axis, (B, 1, T, D): expand_as against (B, S, W, D) is wrong for B > 1
            info_dict["goal_embed_0"] = _goal["embed_0"].unsqueeze(1)

        info_dict = self.rollout(info_dict, action_candidates)

        return self.criterion(info_dict)
