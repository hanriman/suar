import torch
from torch.nn import functional as F

from loss import compute_effective_rank, sadl_supply_loss
from models.module import build_causal_padding_mask


def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean squared error averaged strictly over valid (B, T) transition positions."""
    sq_err = (pred - target).square()
    # Reduce over all feature dims (dim >= 2)
    if sq_err.ndim > 2:
        sq_err = sq_err.mean(dim=tuple(range(2, sq_err.ndim)))
    w = valid_mask.to(device=sq_err.device, dtype=sq_err.dtype)
    denom = w.sum()
    if float(denom.item()) <= 0.0:
        return pred.sum() * 0.0
    return (sq_err * w).sum() / denom


def compute_causal_topdown_cond(
    z2: torch.Tensor,
    *,
    num_l1_transitions: int,
    stride: int,
    topdown_proj: torch.nn.Module,
    topdown_age_emb: torch.nn.Module | None = None,
    valid_mask_2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build strictly causal Level-2 -> Level-1 AdaLN conditioning `topdown_proj(RMSNorm(sg[Z^(2)_{k(t)}]))`.

    For fixed stride `s` and `window_size = 1`, `Z^(2)_k` lives at L1 tick `t_k = k * s`, so
    the causal anchor for L1 transition step `t` is `k(t) = min(floor(t / s), max_valid_k)`.
    """
    if num_l1_transitions <= 0 or z2.size(1) <= 0:
        return z2.new_zeros((z2.size(0), 0, topdown_proj.out_features))

    s = max(1, int(stride))
    t_pos = torch.arange(num_l1_transitions, device=z2.device, dtype=torch.long)
    anchor_k = (t_pos // s).clamp_max(z2.size(1) - 1)  # (T-1,)

    if valid_mask_2 is not None:
        max_k = (
            valid_mask_2.to(device=z2.device, dtype=torch.bool)
            .long()
            .sum(dim=1, keepdim=True)
            .sub(1)
            .clamp(min=0, max=z2.size(1) - 1)
        )
        anchor_k_bt = torch.minimum(anchor_k.unsqueeze(0).expand(z2.size(0), -1), max_k)
        gather_idx = anchor_k_bt.unsqueeze(-1).expand(-1, -1, z2.size(-1))
        z2_anchor = z2.gather(1, gather_idx)
    else:
        anchor_k_bt = anchor_k.unsqueeze(0).expand(z2.size(0), -1)
        z2_anchor = z2.index_select(1, anchor_k)

    # Stop-gradient isolates Level 2 from Level-1 prediction loss; RMSNorm matches SuarSolver.
    c_t = F.rms_norm(z2_anchor.detach(), (z2_anchor.size(-1),))
    cond = topdown_proj(c_t)
    if topdown_age_emb is not None:
        age = (t_pos.unsqueeze(0) - anchor_k_bt * s).clamp(
            min=0, max=int(topdown_age_emb.num_embeddings) - 1
        )
        cond = cond + topdown_age_emb(age)
    return cond


def _zero_touch_module(module: torch.nn.Module, ref: torch.Tensor) -> torch.Tensor:
    """Attach zero-weighted touch to all trainable params so DDP(find_unused_parameters=False) stays safe."""
    acc = ref.sum() * 0.0
    for p in module.parameters():
        if p.requires_grad:
            acc = acc + p.sum() * 0.0
    return acc


def _should_compute_erank(module, stage: str) -> bool:
    if stage != "fit":
        return True
    trainer = getattr(module, "trainer", None)
    if trainer is None:
        return True
    log_every = max(1, int(getattr(trainer, "log_every_n_steps", 50)))
    return int(getattr(trainer, "global_step", 0)) % log_every == 0


def _is_fp16_mixed_fit(module, stage: str, cfg) -> bool:
    if stage != "fit":
        return False
    trainer = getattr(module, "trainer", None)
    precision = getattr(trainer, "precision", None) if trainer is not None else None
    if precision is None and cfg is not None and "trainer" in cfg:
        precision = cfg.trainer.get("precision", None)
    return str(precision) in ("16-mixed", "16", "16-true")


def _check_finite_step_losses(
    module,
    level_losses: list[tuple[int, torch.Tensor]],
    stage: str,
    cfg,
) -> bool:
    nonfinite_levels = [
        lvl for lvl, loss in level_losses if not bool(torch.isfinite(loss).all().item())
    ]
    if not nonfinite_levels:
        if stage == "fit":
            module._nonfinite_fit_streak = 0
        return True
    if _is_fp16_mixed_fit(module, stage, cfg):
        streak = int(getattr(module, "_nonfinite_fit_streak", 0)) + 1
        module._nonfinite_fit_streak = streak
        if streak >= 5:
            raise ValueError(
                f"Non-finite loss encountered at level(s) {nonfinite_levels} "
                f"for {streak} consecutive 16-mixed fit steps!"
            )
        return False
    raise ValueError(
        f"NaN/Inf loss encountered at level(s) {nonfinite_levels} (stage={stage})!"
    )


def _check_finite_level_loss(
    module, level_loss: torch.Tensor, level: int, stage: str, cfg
) -> bool:
    return _check_finite_step_losses(module, [(level, level_loss)], stage, cfg)


def _loss_components(loss_cfg):
    components = {name: loss_cfg[name] for name in ("embed", "pixel", "proprio") if name in loss_cfg}
    return components or {"embed": loss_cfg}


def _loss_term_enabled(component_cfg, name):
    if name == "pred" and name not in component_cfg:
        return True
    if name not in component_cfg:
        return False
    return bool(component_cfg[name].get("enabled", False))


def _loss_term_weight(component_cfg, name):
    if name == "pred" and name not in component_cfg:
        return 1.0
    return float(component_cfg[name].get("weight", 1.0))


def _component_key(component, level):
    if component == "embed":
        return f"embed_{level}"
    return f"{component}_embed_{level}"


def _component_loss_key(loss_name, component, level_suffix):
    if component == "embed":
        return f"{loss_name}_loss{level_suffix}"
    return f"{loss_name}_loss_{component}{level_suffix}"


def _sigreg_module_name(component, level):
    if component == "embed":
        return f"sigreg_level{level}"
    return f"sigreg_{component}_level{level}"


def _pred_component(pred, output, level, component):
    # Fusion-level predictions are [pixel | proprio] along the channel dim (2 for patch
    # tokens, last otherwise).
    if component == "embed":
        return pred
    pixel_embed = output[f"pixel_embed_{level}"]
    dim = 2 if pixel_embed.ndim >= 5 else -1
    pixel_size = pixel_embed.size(dim)
    if component == "pixel":
        return pred.narrow(dim, 0, pixel_size)
    return pred.narrow(dim, pixel_size, pred.size(dim) - pixel_size)


def _finalize_fit_output(output: dict, stage: str) -> dict:
    """Release raw pixel tensors and intermediate autograd graphs from train/val outputs."""
    if stage not in ("fit", "validate"):
        return output
    for key in list(output.keys()):
        if key == "pixels" or key.startswith("pixels_"):
            output.pop(key, None)
            continue
        val = output[key]
        if (stage == "validate" or key != "loss") and torch.is_tensor(val):
            output[key] = val.detach()
    return output


def _resolve_encoder_chunking(enc_cfg: dict) -> tuple[dict, int | None]:
    cfg = dict(enc_cfg)
    raw_chunk = cfg.pop("encode_chunk_size", "auto")
    if str(cfg.get("type", "")).lower() != "vit":
        return cfg, None
    from models.encoders.hf_vit import resolve_vit_encode_chunk_size

    chunk_size, resolved_gc = resolve_vit_encode_chunk_size(
        raw_chunk, cfg.get("grad_checkpointing", False)
    )
    cfg["grad_checkpointing"] = resolved_gc
    return cfg, chunk_size


def hjepa_forward(self, batch, stage, cfg, *, normalize_batch):
    """Encode HJEPA inputs, predict next states, and compute per-level losses."""
    normalize_batch(batch)

    output = self.model.encode_hierarchical(batch)

    total_loss = None
    level_losses: list[tuple[int, torch.Tensor]] = []
    erank_targets: list[tuple[str, torch.Tensor, torch.Tensor | None]] = []
    for level in range(1, int(cfg.num_levels) + 1):
        level_suffix = f"_level{level}"
        level_cfg = cfg[f"level{level}"]
        history_size = int(level_cfg.wm.history_size)
        rollout_n = int(level_cfg.wm.get("rollout_n", 1))
        rollout_loss_weight = float(level_cfg.wm.get("rollout_loss_weight", 1.0))
        jepa = self.model.get_level(level)
        emb = output[f"embed_{level}"]
        act_emb = output[f"action_{level}"]
        valid_mask = output.get(f"valid_mask_{level}", None)

        if valid_mask is not None:
            nsteps = level_cfg.wm.get("nsteps", None)
            if nsteps is not None:
                raise NotImplementedError(
                    f"level{level}.wm.nsteps={nsteps} is not supported in variable-length (valid_mask) forward."
                )
            if rollout_n > 1:
                raise NotImplementedError(
                    f"level{level}.wm.rollout_n={rollout_n} > 1 is not supported in variable-length (valid_mask) forward."
                )
            if float(level_cfg.get("idm_coeff", 0.0)) > 0.0:
                raise NotImplementedError(
                    f"level{level}.idm_coeff > 0 is not supported in variable-length (valid_mask) forward."
                )
            # Variable-length masked teacher-forced prediction over full padded sequence
            vm = valid_mask.to(device=emb.device, dtype=torch.bool)
            if emb.size(1) >= 2:
                trans_mask = vm[:, :-1] & vm[:, 1:]
                attn_mask = build_causal_padding_mask(vm[:, :-1])
                act_in = act_emb[:, :-1]
                topdown_proj = getattr(self.model, "topdown_proj", None)
                if level == 1 and topdown_proj is not None:
                    z2 = output.get("embed_2")
                    if z2 is None:
                        raise KeyError("Direct Top-Down AdaLN requires 'embed_2' in encode_hierarchical output.")
                    l2_stride = int(getattr(self.model.get_level(2), "temporal_stride", 1))
                    topdown_age_emb = getattr(self.model, "topdown_age_emb", None)
                    act_in = act_in + compute_causal_topdown_cond(
                        z2,
                        num_l1_transitions=emb.size(1) - 1,
                        stride=l2_stride,
                        topdown_proj=topdown_proj,
                        topdown_age_emb=topdown_age_emb,
                        valid_mask_2=output.get("valid_mask_2"),
                    )
                duration_embed = getattr(self.model, "duration_embed", None)
                dt_tensor = output.get(f"dt_level{level}", None)
                if level == 2 and duration_embed is not None and dt_tensor is not None:
                    log_dt = dt_tensor.to(device=act_in.device, dtype=torch.float32).clamp_min(1.0).log()
                    act_in = act_in + duration_embed(log_dt).to(dtype=act_in.dtype)
                teacher_pred = jepa.predict(
                    emb[:, :-1], act_in, attn_mask=attn_mask, valid_mask=trans_mask
                )
                pred_emb = teacher_pred
                tgt_emb = emb[:, 1:]
            else:
                trans_mask = vm.new_zeros((emb.size(0), 0))
                teacher_pred = None
                pred_emb = emb[:, :0]
                tgt_emb = emb[:, :0]

            with torch.no_grad():
                if pred_emb.size(1) > 0 and bool(trans_mask.any().item()):
                    output[f"mse_loss{level_suffix}"] = masked_mse_loss(pred_emb, tgt_emb, trans_mask)
                    l1_elem = F.smooth_l1_loss(pred_emb, tgt_emb, reduction="none")
                    if l1_elem.ndim > 2:
                        l1_elem = l1_elem.mean(dim=tuple(range(2, l1_elem.ndim)))
                    w_t = trans_mask.to(dtype=l1_elem.dtype)
                    output[f"l1_loss{level_suffix}"] = (l1_elem * w_t).sum() / w_t.sum().clamp_min(1.0)
                    dt_diag = output.get(f"dt_level{level}", None)
                    if level == 2 and dt_diag is not None:
                        span_cfg = getattr(self.model, "span_cfg", None) or {}
                        dt_lo = int(span_cfg.get("dt_min", 2))
                        dt_hi = int(span_cfg.get("dt_max", 4))
                        for dt_val in range(dt_lo, dt_hi + 1):
                            dt_mask = trans_mask & (dt_diag.to(device=trans_mask.device) == dt_val)
                            if bool(dt_mask.any().item()):
                                output[f"mse_loss{level_suffix}_dt{dt_val}"] = masked_mse_loss(
                                    pred_emb, tgt_emb, dt_mask
                                )
                else:
                    output[f"mse_loss{level_suffix}"] = emb.new_tensor(0.0)
                    output[f"l1_loss{level_suffix}"] = emb.new_tensor(0.0)
                valid_states = emb[vm]
                if valid_states.size(0) > 0:
                    output[f"dim_mean_loss{level_suffix}"] = valid_states.mean()
                    output[f"dim_std_loss{level_suffix}"] = valid_states.std(unbiased=False)
                    output[f"dim_min_loss{level_suffix}"] = valid_states.min()
                    output[f"dim_max_loss{level_suffix}"] = valid_states.max()

            level_loss = None
            for component, component_cfg in _loss_components(level_cfg.loss).items():
                component_emb = output[_component_key(component, level)]
                component_loss = None
                tgt_component = (
                    component_emb.detach()
                    if level_cfg.wm.get("detach_pred_target")
                    else component_emb
                )

                if _loss_term_enabled(component_cfg, "pred"):
                    if teacher_pred is not None and bool(trans_mask.any().item()):
                        pred_loss = masked_mse_loss(
                            _pred_component(teacher_pred, output, level, component),
                            tgt_component[:, 1:],
                            trans_mask,
                        )
                    else:
                        pred_loss = _zero_touch_module(jepa, component_emb)
                        if level == 1:
                            td_proj = getattr(self.model, "topdown_proj", None)
                            if td_proj is not None:
                                pred_loss = pred_loss + _zero_touch_module(td_proj, component_emb)
                            td_age = getattr(self.model, "topdown_age_emb", None)
                            if td_age is not None:
                                pred_loss = pred_loss + _zero_touch_module(td_age, component_emb)
                        if level == 2:
                            dur_emb = getattr(self.model, "duration_embed", None)
                            if dur_emb is not None:
                                pred_loss = pred_loss + _zero_touch_module(dur_emb, component_emb)
                    output[_component_loss_key("teacher_forcing", component, level_suffix)] = pred_loss
                    output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                    component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss

                if _loss_term_enabled(component_cfg, "sigreg"):
                    sigreg = getattr(self, _sigreg_module_name(component, level))
                    sigreg_loss = sigreg(component_emb.flatten(2), mask=vm)
                    output[_component_loss_key("sigreg", component, level_suffix)] = sigreg_loss
                    weighted_sigreg_loss = _loss_term_weight(component_cfg, "sigreg") * sigreg_loss
                    component_loss = (
                        weighted_sigreg_loss
                        if component_loss is None
                        else component_loss + weighted_sigreg_loss
                    )

                if component_loss is None:
                    continue
                output[f"{component}_loss{level_suffix}"] = component_loss
                level_loss = component_loss if level_loss is None else level_loss + component_loss

            erank_targets.append((level_suffix, emb, vm))

            action_sigreg_coeff = float(level_cfg.get("action_sigreg_coeff", 0.0))
            if action_sigreg_coeff > 0.0:
                action_sigreg = getattr(self, _sigreg_module_name("action", level))
                if emb.size(1) >= 2:
                    action_sigreg_loss = action_sigreg(
                        act_emb[:, : emb.size(1) - 1].flatten(2), mask=trans_mask
                    )
                else:
                    dummy_act = emb.new_zeros((emb.size(0), 1, act_emb.size(-1)))
                    dummy_mask = vm.new_zeros((emb.size(0), 1), dtype=torch.bool)
                    action_sigreg_loss = action_sigreg(dummy_act, mask=dummy_mask)
                output[_component_loss_key("sigreg", "action", level_suffix)] = action_sigreg_loss
                weighted_action_sigreg = action_sigreg_coeff * action_sigreg_loss
                level_loss = (
                    weighted_action_sigreg
                    if level_loss is None
                    else level_loss + weighted_action_sigreg
                )

            sadl_cfg = level_cfg.get("sadl", None)
            if sadl_cfg and bool(sadl_cfg.get("enabled", False)):
                sadl_weight = float(sadl_cfg.get("weight", 0.01))
                s_loss = sadl_supply_loss(emb, mask=vm)
                output[f"sadl_loss{level_suffix}"] = s_loss
                level_loss = (
                    s_loss * sadl_weight if level_loss is None else level_loss + sadl_weight * s_loss
                )

            if level_loss is None:
                continue
            output[f"loss{level_suffix}"] = level_loss
            level_losses.append((level, level_loss))
            total_loss = level_loss if total_loss is None else total_loss + level_loss
            continue

        nsteps = level_cfg.wm.get("nsteps", None)
        if nsteps is not None:
            pred_passes = jepa.parallel_unroll(emb, act_emb, int(nsteps))
            pred_emb = pred_passes.mean(dim=0)[:, 1:]
            tgt_emb = emb[:, 1:]
        elif rollout_n == 1:
            teacher_pred = jepa.predict(emb[:, :history_size], act_emb[:, :history_size])
            pred_emb = teacher_pred
            tgt_emb = emb[:, 1 : history_size + 1]
        else:
            teacher_pred = jepa.predict(emb[:, :history_size], act_emb[:, :history_size])
            rollout = emb[:, :history_size]
            for step in range(rollout_n):
                pred_step = jepa.predict(
                    rollout[:, -history_size:], act_emb[:, step : step + history_size]
                )[:, -1:]
                rollout = torch.cat([rollout, pred_step], dim=1)
            pred_emb = rollout[:, history_size:]
            tgt_emb = emb[:, history_size : history_size + rollout_n]

        with torch.no_grad():
            output[f"mse_loss{level_suffix}"] = F.mse_loss(pred_emb, tgt_emb)
            output[f"l1_loss{level_suffix}"] = F.smooth_l1_loss(pred_emb, tgt_emb)
            output[f"dim_mean_loss{level_suffix}"] = tgt_emb.mean()
            output[f"dim_std_loss{level_suffix}"] = tgt_emb.std()
            output[f"dim_min_loss{level_suffix}"] = tgt_emb.min()
            output[f"dim_max_loss{level_suffix}"] = tgt_emb.max()

        level_loss = None
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            component_emb = output[_component_key(component, level)]
            component_loss = None
            tgt_component = (
                component_emb.detach() if level_cfg.wm.get("detach_pred_target") else component_emb
            )

            if _loss_term_enabled(component_cfg, "pred") and nsteps is not None:
                # Position 0 is the re-injected ground truth: score frames 1..T only, as teacher forcing.
                pred_component = _pred_component(pred_passes, output, level, component)[:, :, 1:]
                pred_loss = F.mse_loss(pred_component, tgt_component[:, 1:].unsqueeze(0).expand_as(pred_component))
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss
            elif _loss_term_enabled(component_cfg, "pred"):
                teacher_forcing_loss = F.mse_loss(
                    _pred_component(teacher_pred, output, level, component),
                    tgt_component[:, 1 : history_size + 1],
                )
                output[_component_loss_key("teacher_forcing", component, level_suffix)] = (
                    teacher_forcing_loss
                )
                if rollout_n == 1:
                    pred_loss = teacher_forcing_loss
                else:
                    rollout_loss = F.mse_loss(
                        _pred_component(pred_emb, output, level, component),
                        tgt_component[:, history_size : history_size + rollout_n],
                    )
                    output[_component_loss_key("rollout", component, level_suffix)] = rollout_loss
                    if history_size > 1:
                        pred_loss = teacher_forcing_loss + rollout_loss_weight * rollout_loss
                    else:
                        pred_loss = rollout_loss_weight * rollout_loss
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss

            if _loss_term_enabled(component_cfg, "sigreg"):
                sigreg = getattr(self, _sigreg_module_name(component, level))
                sigreg_loss = sigreg(component_emb.flatten(2).transpose(0, 1))
                output[_component_loss_key("sigreg", component, level_suffix)] = sigreg_loss
                weighted_sigreg_loss = _loss_term_weight(component_cfg, "sigreg") * sigreg_loss
                component_loss = (
                    weighted_sigreg_loss
                    if component_loss is None
                    else component_loss + weighted_sigreg_loss
                )

            if component_loss is None:
                continue
            output[f"{component}_loss{level_suffix}"] = component_loss
            level_loss = component_loss if level_loss is None else level_loss + component_loss

        action_sigreg_coeff = float(level_cfg.get("action_sigreg_coeff", 0.0))
        if action_sigreg_coeff > 0:
            action_sigreg_loss = getattr(self, _sigreg_module_name("action", level))(
                act_emb[:, : emb.size(1) - 1].transpose(0, 1)
            )
            output[_component_loss_key("sigreg", "action", level_suffix)] = action_sigreg_loss
            level_loss = level_loss + action_sigreg_coeff * action_sigreg_loss

        idm_coeff = float(level_cfg.get("idm_coeff", 0.0))
        if idm_coeff > 0:
            idm_loss = jepa.idm_loss_fn(emb, act_emb)
            output[f"idm_loss{level_suffix}"] = idm_loss
            level_loss = level_loss + idm_coeff * idm_loss

        erank_targets.append((level_suffix, emb, None))

        sadl_cfg = level_cfg.get("sadl", None)
        if sadl_cfg and bool(sadl_cfg.get("enabled", False)):
            sadl_weight = float(sadl_cfg.get("weight", 0.01))
            s_loss = sadl_supply_loss(emb)
            output[f"sadl_loss{level_suffix}"] = s_loss
            level_loss = s_loss * sadl_weight if level_loss is None else level_loss + sadl_weight * s_loss

        if level_loss is None:
            continue
        output[f"loss{level_suffix}"] = level_loss
        level_losses.append((level, level_loss))
        total_loss = level_loss if total_loss is None else total_loss + level_loss

    step_is_finite = _check_finite_step_losses(self, level_losses, stage, cfg)
    if step_is_finite and _should_compute_erank(self, stage):
        for level_suffix, emb_t, vm_t in erank_targets:
            output[f"erank{level_suffix}"] = (
                compute_effective_rank(emb_t, mask=vm_t, center=False)
                if vm_t is not None
                else compute_effective_rank(emb_t, center=False)
            )

    eranks = [
        output[f"erank_level{lvl}"]
        for lvl in range(1, int(cfg.num_levels) + 1)
        if f"erank_level{lvl}" in output and bool(torch.isfinite(output[f"erank_level{lvl}"]).all().item())
    ]
    if eranks:
        output["erank_min"] = torch.stack(eranks).min()

    output["loss"] = total_loss

    metrics_dict = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if ("loss" in k or k.startswith("erank")) and torch.is_tensor(v)
    }
    self.log_dict(metrics_dict, on_step=True, sync_dist=(stage != "fit"))

    return _finalize_fit_output(output, stage)


def create_world_model(cfg):
    from loss import InverseDynamicsLoss, InverseDynamicsModel, SIGReg
    from models.encoders.build_encoder import build_encoder
    from models.encoders.seq_encoder import (
        CausalSegmentActionPooler,
        SequenceEncoder,
        SequenceMLPEncoder,
    )
    from models.hjepa import HJEPA
    from models.jepa import FusionEncoder, JEPA, ProjectedEncoder, ProjectedPredictor
    from models.module import Embedder, build_projector
    from models.predictors.predictors import ARPredictor, CausalTransformerPredictor

    jepas = []
    embed_dims = {}
    pixel_embed_dims = {}
    proprio_embed_dims = {}

    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        target_length = int(level_cfg.wm.history_size) + int(level_cfg.wm.get("rollout_n", 1))
        encoder_cfg = dict(level_cfg.encoder)
        encoder_projector_cfg = encoder_cfg.pop("projector")

        if level_cfg.wm.get("use_proprio", False):
            pixel_spec = encoder_cfg.pop("pixel_encoder")
            proprio_spec = encoder_cfg.pop("proprio_encoder")

            pixel_enc_cfg, pixel_chunk_size = _resolve_encoder_chunking(pixel_spec["encoder"])
            pixel_base_encoder, hidden_dim = build_encoder(
                pixel_enc_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            pixel_output_dim = int(pixel_spec["projector"].get("output_dim", hidden_dim))
            pixel_encoder = ProjectedEncoder(
                pixel_base_encoder,
                build_projector(
                    pixel_spec["projector"],
                    input_dim=hidden_dim,
                    output_dim=pixel_output_dim,
                ),
                encode_chunk_size=pixel_chunk_size,
            )

            proprio_encoder_cfg = dict(proprio_spec["encoder"])
            proprio_encoder_cfg.setdefault("input_dim", int(level_cfg.wm.proprio_dim))
            proprio_encoder_cfg.setdefault("output_dim", int(level_cfg.wm.proprio_emb_dim))
            proprio_base_encoder, proprio_hidden_dim = build_encoder(
                proprio_encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            proprio_output_dim = int(
                proprio_spec["projector"].get("output_dim", proprio_encoder_cfg["output_dim"])
            )
            proprio_encoder = ProjectedEncoder(
                proprio_base_encoder,
                build_projector(
                    proprio_spec["projector"],
                    input_dim=proprio_hidden_dim,
                    output_dim=proprio_output_dim,
                ),
            )

            hidden_dim = int(hidden_dim)
            embed_dim = int(level_cfg.wm.get("embed_dim", hidden_dim))
            pixel_embed_dims[level] = pixel_output_dim
            proprio_embed_dims[level] = proprio_output_dim
            encoder = FusionEncoder(
                pixel_encoder=pixel_encoder,
                proprio_encoder=proprio_encoder,
                projector=build_projector(
                    encoder_projector_cfg,
                    input_dim=pixel_output_dim + proprio_output_dim,
                    output_dim=embed_dim,
                ),
                proprio_key="proprio" if level == 1 else "proprio_input",
            )
        else:
            resolved_encoder_cfg, encode_chunk_size = _resolve_encoder_chunking(encoder_cfg)
            base_encoder, hidden_dim = build_encoder(
                resolved_encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            embed_dim = int(level_cfg.wm.get("embed_dim", hidden_dim))
            encoder = ProjectedEncoder(
                base_encoder,
                build_projector(
                    encoder_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
                encode_chunk_size=encode_chunk_size,
            )
        embed_dims[level] = embed_dim

        predictor_cfg = dict(level_cfg.predictor)
        if predictor_cfg.pop("type", None) == "causal_transformer":
            predictor = CausalTransformerPredictor(input_dim=embed_dim, **predictor_cfg)
        else:
            predictor_projector_cfg = predictor_cfg.pop("projector")
            var_len = bool(cfg.data.dataset.get("variable_length", False))
            if var_len and "max_seq_len" not in predictor_cfg:
                predictor_cfg["max_seq_len"] = int(
                    cfg.data.dataset.get("max_level1_frames", 32)
                )
            predictor = ProjectedPredictor(
                ARPredictor(
                    num_frames=level_cfg.wm.history_size,
                    input_dim=embed_dim,
                    output_dim=hidden_dim,
                    **predictor_cfg,
                ),
                build_projector(
                    predictor_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
            )

        action_encoder = None
        queue_size = 0
        action_queue_dim = None
        if "action_encoder" in level_cfg:
            action_encoder_kwargs = dict(level_cfg.action_encoder)
            queue_size = int(action_encoder_kwargs.pop("queue_size", 0))
            ae_type = action_encoder_kwargs.pop("type", "sequence")
            if ae_type == "causal_segment":
                action_encoder = CausalSegmentActionPooler(
                    input_dim=int(action_encoder_kwargs.get("input_dim", embed_dims[level - 1])),
                    output_dim=int(action_encoder_kwargs.get("output_dim", 4)),
                    d_model=int(action_encoder_kwargs.get("d_model", 128)),
                    nhead=int(action_encoder_kwargs.get("nhead", 4)),
                    ffn_dim=int(action_encoder_kwargs.get("ffn_dim", 256)),
                    dropout=float(action_encoder_kwargs.get("dropout", 0.0)),
                    final_ln=bool(action_encoder_kwargs.get("final_ln", True)),
                )
            elif ae_type == "mlp":
                action_encoder = SequenceMLPEncoder(
                    temporal_stride=int(level_cfg.get("stride", 1)), **action_encoder_kwargs
                )
            else:
                action_encoder = SequenceEncoder(**action_encoder_kwargs)
            action_queue_dim = int(getattr(action_encoder, "output_dim", 0)) or None

        action_embed_kwargs = dict(level_cfg.get("action_embed", {}))
        if action_embed_kwargs.pop("type", None) == "identity":
            action_embed = torch.nn.Identity()
        else:
            if level == 1:
                action_embed_kwargs["input_dim"] = (
                    cfg.data.dataset.level1.frameskip * cfg.level1.wm.action_dim
                )
            action_embed_kwargs["emb_dim"] = embed_dim
            action_embed = Embedder(**action_embed_kwargs)

        jepa = JEPA(
            encoder=encoder,
            predictor=predictor,
            action_embed=action_embed,
            action_encoder=action_encoder,
            level=level,
            action_queue_size=queue_size,
            action_queue_dim=action_queue_dim,
            temporal_stride=int(level_cfg.get("stride", 1)),
            temporal_window_size=int(level_cfg.get("window_size", 1)),
            target_length=target_length,
        )

        if float(level_cfg.get("idm_coeff", 0.0)) > 0:
            jepa.idm_loss_fn = InverseDynamicsLoss(
                InverseDynamicsModel(
                    state_dim=embed_dim,
                    hidden_dim=int(level_cfg.idm.hidden_dim),
                    action_dim=int(level_cfg.predictor.action_dim),
                )
            )

        jepas.append(jepa)

    topdown_proj = None
    topdown_age_emb = None
    duration_embed = None
    dt_action_queues = None
    span_cfg = None
    suar_cfg = cfg.get("suar", None) or {}
    if bool(suar_cfg.get("topdown_adaln", False)):
        if int(cfg.num_levels) < 2:
            raise ValueError("suar.topdown_adaln=True requires cfg.num_levels >= 2.")
        topdown_proj = torch.nn.Linear(embed_dims[2], embed_dims[1])
        torch.nn.init.zeros_(topdown_proj.weight)
        torch.nn.init.zeros_(topdown_proj.bias)
        if bool(suar_cfg.get("use_anchor_age_emb", False)):
            max_age = int(
                suar_cfg.get(
                    "max_anchor_age",
                    max(1, int(cfg.level2.get("stride", 1)) + 8),
                )
            )
            topdown_age_emb = torch.nn.Embedding(max_age + 1, embed_dims[1])
            torch.nn.init.zeros_(topdown_age_emb.weight)

    if bool(suar_cfg.get("variable_dt", False)):
        from models.suar import DtBucketedActionQueue, LogDurationEmbedding

        if int(cfg.num_levels) != 2:
            raise ValueError("suar.variable_dt=True currently requires cfg.num_levels == 2.")
        ae_type = str(cfg.level2.get("action_encoder", {}).get("type", "sequence"))
        if ae_type not in ("causal_segment", "sequence"):
            raise ValueError(
                "suar.variable_dt=True requires level2.action_encoder.type in "
                f"('causal_segment', 'sequence'), got {ae_type!r}."
            )
        dt_min = int(suar_cfg.get("dt_min", 2))
        dt_max = int(suar_cfg.get("dt_max", 4))
        if ae_type == "sequence":
            max_chunk = int(cfg.level2.get("action_encoder", {}).get("max_chunk", 0))
            if max_chunk < dt_max:
                raise ValueError(
                    f"level2.action_encoder.max_chunk={max_chunk} must be >= suar.dt_max={dt_max} "
                    "for SequenceEncoder under suar.variable_dt=True."
                )
        raw_weights = suar_cfg.get("dt_weights", None)
        span_cfg = {
            "dt_min": dt_min,
            "dt_max": dt_max,
            "homo_prob": float(suar_cfg.get("homo_prob", 0.5)),
            "dt_weights": None if raw_weights is None else [float(w) for w in raw_weights],
        }
        duration_embed = LogDurationEmbedding(
            emb_dim=embed_dims[2],
            num_freqs=int(suar_cfg.get("duration_num_freqs", 16)),
            hidden_dim=suar_cfg.get("duration_hidden_dim", None),
        )
        dt_action_queues = DtBucketedActionQueue(
            dt_min=dt_min,
            dt_max=dt_max,
            action_dim=int(cfg.level2.action_encoder.get("output_dim", 4)),
            capacity=int(suar_cfg.get("dt_queue_capacity", 1000)),
        )

    world_model = HJEPA(
        jepas=jepas,
        topdown_proj=topdown_proj,
        topdown_age_emb=topdown_age_emb,
        duration_embed=duration_embed,
        dt_action_queues=dt_action_queues,
        span_cfg=span_cfg,
    )
    world_model.embed_dims = embed_dims
    world_model.pixel_embed_dims = pixel_embed_dims
    world_model.proprio_embed_dims = proprio_embed_dims

    losses = {}
    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            if not _loss_term_enabled(component_cfg, "sigreg"):
                continue
            sigreg_cfg = component_cfg.sigreg
            sigreg_kwargs = {
                k: v for k, v in sigreg_cfg.items() if k not in {"enabled", "weight"}
            }
            losses[_sigreg_module_name(component, level)] = SIGReg(**sigreg_kwargs)
        if float(level_cfg.get("action_sigreg_coeff", 0.0)) > 0:
            losses[_sigreg_module_name("action", level)] = SIGReg()

    return world_model, losses
