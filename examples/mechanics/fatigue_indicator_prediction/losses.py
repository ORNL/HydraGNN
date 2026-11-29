"""Fatigue prediction kernels migrated from paper/fip-r2-release (342b80e9)."""

import torch


class _HeteroscedasticTopdecLoss:
    """Phase L5 — heteroscedastic Gaussian NLL on per-grain MAX channels +
    plain Huber on per-grain mean channels + optional topdec aux on μ_max.

    Architecture contract. Per-grain head emits N_grains × 12 channels:
      [..., 0:4]   = μ predictions for max channels (4 cells: lcf_fs, lcf_wp, hcf_fs, hcf_wp)
      [..., 4:8]   = μ predictions for mean channels (4 cells; within-grain mean)
      [..., 8:12]  = log_σ predictions for max channels (paired with 0:4)

    Target is N_grains × 12 with dummy zeros in [..., 8:12] (the σ slots
    are not supervised — they're nuisance parameters). The loss class
    ignores the σ target slots.

    NLL on max channels (per cell):
        L_NLL = 0.5 · log(σ²) + 0.5 · (μ_pred − target)² / σ²
              = log_σ + 0.5 · residual² · exp(-2·log_σ)

    Plain Huber on mean channels.

    Optional topdec aux on μ_max: 0.5·MSE on per-channel top-decile of
    true MAX (provides tail magnitude pressure independent of σ output).
    Set λ_topdec=0 to use pure NLL.

    σ floor: clamp log_σ ≥ log_sigma_floor (default −3, i.e. σ ≥ 0.05) to
    prevent the NLL from collapsing to σ→0 early in training.

    The predicted scale is fitted through the likelihood without a separate
    scale target. Each scale controls how the likelihood weights the grain
    residual.
    """

    def __init__(
        self,
        n_max: int = 4,
        n_mean: int = 4,
        n_extra: int = 0,
        lam_topdec: float = 0.0,
        top_frac: float = 0.10,
        delta: float = 1.0,
        log_sigma_floor: float = -3.0,
    ):
        self.n_max = int(n_max)
        self.n_mean = int(n_mean)
        self.n_extra = int(n_extra)
        self.lam_topdec = float(lam_topdec)
        self.top_frac = float(top_frac)
        self.delta = float(delta)
        self.log_sigma_floor = float(log_sigma_floor)

    def __call__(self, pred, target):
        nm = self.n_max
        nn = self.n_mean
        ne = self.n_extra  # extra supervised distribution-shape targets (Huber)
        n_super = nm + nn + ne
        n_total = n_super + nm  # σ_pn block paired with first nm channels

        # Single-channel fall-back (called on per-graph head): plain Huber.
        if pred.dim() < 2:
            return torch.nn.functional.huber_loss(pred, target, delta=self.delta)

        # If the per-grain head doesn't have the σ extension, fall back to
        # plain Huber (defensive: cell may be miswired).
        if pred.shape[-1] != n_total:
            target_eff = target[..., : pred.shape[-1]] if target.dim() >= 1 else target
            return torch.nn.functional.huber_loss(pred, target_eff, delta=self.delta)

        mu_max = pred[..., :nm]
        mu_mean = pred[..., nm : nm + nn]
        # n_extra supervised distribution-shape channels in the middle
        # (e.g. lognormal_μ, lognormal_σ, p90, p99 — depends on recipe).
        # σ block remains paired with the first nm channels (max).
        if ne > 0:
            mu_extra = pred[..., nm + nn : nm + nn + ne]
            target_extra = target[..., nm + nn : nm + nn + ne]
        log_sigma = pred[..., nm + nn + ne :]
        target_max = target[..., :nm]
        target_mean = target[..., nm : nm + nn]

        log_sigma_eff = torch.clamp(log_sigma, min=self.log_sigma_floor)
        log_var = 2.0 * log_sigma_eff
        inv_var = torch.exp(-log_var)

        diff = mu_max - target_max
        nll = 0.5 * (log_var + diff * diff * inv_var)
        valid_max = torch.isfinite(target_max)
        nll = torch.where(valid_max, nll, torch.zeros_like(nll))
        n_v_max = valid_max.sum().clamp(min=1).float()
        nll_loss = nll.sum() / n_v_max

        diff_mean = mu_mean - target_mean
        absd = diff_mean.abs()
        huber_mean = torch.where(
            absd < self.delta,
            0.5 * diff_mean * diff_mean,
            self.delta * (absd - 0.5 * self.delta),
        )
        valid_mean = torch.isfinite(target_mean)
        huber_mean = torch.where(valid_mean, huber_mean, torch.zeros_like(huber_mean))
        n_v_mean = valid_mean.sum().clamp(min=1).float()
        huber_mean_loss = huber_mean.sum() / n_v_mean

        loss = nll_loss + huber_mean_loss

        # Huber on extra supervised distribution-shape channels (NEW for
        # node-level distribution targets — Proposals A/B/C 2026-05-06).
        # n_extra=0 ⇒ this branch is a no-op; recipe sets n_extra via
        # `_distA` / `_distB` / `_distC` suffix.
        if ne > 0:
            diff_extra = mu_extra - target_extra
            absd_e = diff_extra.abs()
            huber_extra = torch.where(
                absd_e < self.delta,
                0.5 * diff_extra * diff_extra,
                self.delta * (absd_e - 0.5 * self.delta),
            )
            valid_extra = torch.isfinite(target_extra)
            huber_extra = torch.where(
                valid_extra, huber_extra, torch.zeros_like(huber_extra)
            )
            n_v_extra = valid_extra.sum().clamp(min=1).float()
            huber_extra_loss = huber_extra.sum() / n_v_extra
            loss = loss + huber_extra_loss

        # Optional topdec aux on μ_max — adds tail magnitude pressure even
        # when σ output absorbs residual variance.
        if self.lam_topdec > 0:
            tail_terms = []
            for k in range(nm):
                tk = target_max[..., k]
                vk = valid_max[..., k]
                if not vk.any():
                    continue
                col = tk[vk]
                thr = torch.quantile(col, 1.0 - self.top_frac)
                mask = (tk >= thr) & vk
                if mask.any():
                    rk = (mu_max[..., k] - tk)[mask]
                    tail_terms.append((rk * rk).mean())
            if tail_terms:
                loss = loss + self.lam_topdec * torch.stack(tail_terms).mean()

        return loss


class _HeteroscedasticPergraphLoss:
    """Phase L6 — heteroscedastic Gaussian NLL on the per-graph head's 4
    SVE-MAX channels. Sister of `_HeteroscedasticTopdecLoss` at the SVE level.

    Architecture contract. Per-graph head emits N_graphs × 17 channels:
      [..., 0:4]   = μ predictions for the 4 SVE-MAX cells (lcf_fs, lcf_wp,
                       hcf_fs, hcf_wp — order set by `_V9_PERGRAPH_TARGETS_13`)
      [..., 4:8]   = μ predictions for 4 within-SVE μ cells (ve_mu)
      [..., 8:13]  = μ predictions for 5 cyclic-plasticity mech QoIs
      [..., 13:17] = log_σ predictions paired with the 4 SVE-MAX cells

    Target shape: N_graphs × 17 with zeros in [..., 13:17] (σ slots are
    unsupervised nuisance parameters).

    Loss = NLL(μ_max, σ_max, target_max)              averaged over 4 cells
         + Huber(μ_ve_mu, target_ve_mu)               averaged over 4 cells
         + Huber(μ_mech, target_mech)                 averaged over 5 mech QoIs

    The graph loss omits the top-decile auxiliary term.

    σ floor: log_σ ≥ log_sigma_floor (default −3 → σ ≥ 0.05).

    Why this is different from v8's failed per-SVE β attempt: that treated β
    as a SUPERVISED regression target where β was sampling-noise-dominated
    (β R²≈0.067; ~30 grains per SVE → high MoM variance). Here σ is a
    nuisance parameter inferred to make NLL smaller per SVE.
    """

    def __init__(
        self,
        n_max: int = 4,
        n_ve_mu: int = 4,
        n_mech: int = 6,
        delta: float = 1.0,
        log_sigma_floor: float = -3.0,
    ):
        # n_mech default updated 2026-05-06 (was 5) per the mech-QoI redesign:
        # yield_stress, hardening_modulus, Wp_lcf, Wp_hcf, sigma_amp_lcf, sigma_amp_hcf.
        self.n_max = int(n_max)
        self.n_ve_mu = int(n_ve_mu)
        self.n_mech = int(n_mech)
        self.delta = float(delta)
        self.log_sigma_floor = float(log_sigma_floor)

    def __call__(self, pred, target):
        nm, nv, nq = self.n_max, self.n_ve_mu, self.n_mech
        n_super = nm + nv + nq
        n_total = n_super + nm

        if pred.dim() < 2:
            return torch.nn.functional.huber_loss(pred, target, delta=self.delta)
        if pred.shape[-1] != n_total:
            target_eff = target[..., : pred.shape[-1]] if target.dim() >= 1 else target
            return torch.nn.functional.huber_loss(pred, target_eff, delta=self.delta)

        mu_max = pred[..., :nm]
        mu_ve_mu = pred[..., nm : nm + nv]
        mu_mech = pred[..., nm + nv : n_super]
        log_sigma = pred[..., n_super:]
        target_max = target[..., :nm]
        target_ve_mu = target[..., nm : nm + nv]
        target_mech = target[..., nm + nv : n_super]

        log_sigma_eff = torch.clamp(log_sigma, min=self.log_sigma_floor)
        log_var = 2.0 * log_sigma_eff
        inv_var = torch.exp(-log_var)

        diff_max = mu_max - target_max
        nll = 0.5 * (log_var + diff_max * diff_max * inv_var)
        valid_max = torch.isfinite(target_max)
        nll = torch.where(valid_max, nll, torch.zeros_like(nll))
        nll_loss = nll.sum() / valid_max.sum().clamp(min=1).float()

        def _huber_block(diff, target_block):
            absd = diff.abs()
            base = torch.where(
                absd < self.delta,
                0.5 * diff * diff,
                self.delta * (absd - 0.5 * self.delta),
            )
            valid = torch.isfinite(target_block)
            base = torch.where(valid, base, torch.zeros_like(base))
            return base.sum() / valid.sum().clamp(min=1).float()

        huber_ve_mu = _huber_block(mu_ve_mu - target_ve_mu, target_ve_mu)
        huber_mech = _huber_block(mu_mech - target_mech, target_mech)
        return nll_loss + huber_ve_mu + huber_mech


class _HetMultiHead:
    """Phase L6 dispatcher — routes per-grain-shape pred to `pn_loss` and
    per-graph-shape pred to `pg_loss`. HydraGNN calls model.loss_function
    once per output head; we detect head by pred.shape[-1].

    Layouts (when corresponding use_heteroscedastic_*=True):
      per-grain head: shape (N_grains, pn_total)  — default 12 (8 supervised + 4 σ)
      per-graph head: shape (N_graphs, pg_total)  — default 17 (13 supervised + 4 σ)

    Unrecognised shapes fall back to plain Huber on the supervised slice.
    """

    def __init__(
        self,
        pn_loss=None,
        pg_loss=None,
        pn_total: int = 12,
        pg_total: int = 18,
        delta: float = 1.0,
    ):
        # pg_total default updated 2026-05-06 (was 17). After the mech-QoI
        # redesign the per-graph head emits 4 SVE-MAX + 4 ve_mu + 6 mech = 14
        # supervised + 4 σ outputs = 18 total channels when L6 het is on.
        self.pn_loss = pn_loss
        self.pg_loss = pg_loss
        self.pn_total = int(pn_total)
        self.pg_total = int(pg_total)
        self.delta = float(delta)

    def __call__(self, pred, target):
        if pred.dim() >= 2:
            shape = pred.shape[-1]
            if shape == self.pn_total and self.pn_loss is not None:
                return self.pn_loss(pred, target)
            if shape == self.pg_total and self.pg_loss is not None:
                return self.pg_loss(pred, target)
        if target.dim() >= 1 and pred.shape[-1] != target.shape[-1]:
            target = target[..., : pred.shape[-1]]
        return torch.nn.functional.huber_loss(pred, target, delta=self.delta)


def paper_loss():
    """Joint grain/graph likelihood, Huber auxiliary targets and grain-tail MSE."""
    return _HetMultiHead(
        pn_loss=_HeteroscedasticTopdecLoss(n_extra=8, lam_topdec=0.5, top_frac=0.1),
        pg_loss=_HeteroscedasticPergraphLoss(),
        pn_total=20,
        pg_total=18,
    )
