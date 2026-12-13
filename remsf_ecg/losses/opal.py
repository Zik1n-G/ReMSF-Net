from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
LABELS = {'A': 0, 'N': 1, 'O': 2, 'U': 3, 'X': 4}

@dataclass(frozen=True)
class OpalConfig:
    af_low_frac: float = 0.3
    o_hard_frac: float = 0.35
    n_hard_frac: float = 0.25
    knee_ao_margin: float = 2.6
    knee_an_margin: float = 3.2
    rank_ao_margin: float = 2.4
    rank_an_margin: float = 3.0
    softplus_beta: float = 2.0
    w_knee_ao: float = 0.45
    w_knee_an: float = 0.35
    w_rank_ao: float = 0.3
    w_rank_an: float = 0.15
    qual_clean_hard_frac: float = 0.2
    qual_knee_margin: float = 2.4
    w_qual_knee: float = 0.3
    qual_rhy_grad_eta: float = 0.25
    logit_cap: float = 7.0
    w_logit_cap: float = 0.002
OPAL = OpalConfig()

def _pairwise_margin_softplus(pos_scores: torch.Tensor, neg_scores: torch.Tensor, margin: float, beta: float) -> torch.Tensor:
    diff = pos_scores[:, None] - neg_scores[None, :]
    return F.softplus(beta * (margin - diff)).mean() / beta

def opal_parts(logits: torch.Tensor, label: torch.Tensor, weight: torch.Tensor, head: str='joint', cfg: OpalConfig=OPAL) -> tuple[torch.Tensor, torch.Tensor]:
    usable = label != LABELS['U']
    af = label == LABELS['A']
    cap_pen = F.relu(logits.abs() - cfg.logit_cap).pow(2).mean(dim=1)
    if head == 'stage1':
        s_bin = logits[:, 0]
        ce_bin = F.binary_cross_entropy_with_logits(s_bin, af.float(), reduction='none') + cfg.w_logit_cap * cap_pen
        rhythm = (ce_bin * weight * usable).sum()
        if torch.any(af & usable) and torch.any(~af & usable):
            s_pos = s_bin[af & usable]
            s_neg = s_bin[~af & usable]
            k_p = min(len(s_pos), max(1, math.ceil(cfg.af_low_frac * len(s_pos))))
            k_n = min(len(s_neg), max(1, math.ceil(cfg.o_hard_frac * len(s_neg))))
            knee = _pairwise_margin_softplus(torch.topk(s_pos, k_p, largest=False).values, torch.topk(s_neg, k_n, largest=True).values, cfg.knee_ao_margin, cfg.softplus_beta)
            rhythm = rhythm + cfg.w_knee_ao * knee * (weight * usable).sum().clamp_min(1.0)
        return (rhythm, logits.new_zeros(()))
    rhythm_count = 3
    q = logits[:, :rhythm_count]
    lse_all = torch.logsumexp(q, dim=1)
    quality = logits.new_zeros(())
    if head == 'joint':
        lse_q = cfg.qual_rhy_grad_eta * lse_all + (1.0 - cfg.qual_rhy_grad_eta) * lse_all.detach()
        q_log_odds = logits[:, -1] - lse_q
        q_bce = F.binary_cross_entropy_with_logits(q_log_odds, (~usable).float(), reduction='none')
        quality = ((q_bce + cfg.w_logit_cap * cap_pen) * weight).sum()
        if torch.any(~usable) and torch.any(usable):
            q_u = q_log_odds[~usable]
            q_clean = q_log_odds[usable]
            k_clean = min(len(q_clean), max(1, math.ceil(cfg.qual_clean_hard_frac * len(q_clean))))
            q_clean_hard = torch.topk(q_clean, k_clean, largest=True).values
            q_knee = _pairwise_margin_softplus(q_u, q_clean_hard, cfg.qual_knee_margin, cfg.softplus_beta)
            quality = quality + cfg.w_qual_knee * q_knee * weight.sum().clamp_min(1.0)
    if not torch.any(usable):
        return (logits.sum() * 0.0, quality)
    target = label.clamp(max=2)
    selected = q.gather(1, target[:, None])[:, 0]
    selected = torch.where(label == LABELS['X'], torch.logsumexp(q[:, 1:], dim=1), selected)
    ce_per_row = lse_all - selected
    rhythm_sum = (ce_per_row * weight * usable).sum()
    q_u = q[usable]
    y_u = label[usable]
    w_sum = (weight * usable).sum().clamp_min(1.0)
    s_raw = q_u[:, 0] - torch.logsumexp(q_u[:, 1:3], dim=1)
    is_a = y_u == LABELS['A']
    is_o = (y_u == LABELS['O']) | (y_u == LABELS['X'])
    is_n = y_u == LABELS['N']
    extra_mean = logits.new_zeros(())
    if torch.any(is_a):
        s_a = s_raw[is_a]
        k_a = min(len(s_a), max(1, math.ceil(cfg.af_low_frac * len(s_a))))
        s_a_low = torch.topk(s_a, k_a, largest=False).values
        if torch.any(is_o):
            s_o = s_raw[is_o]
            k_o = min(len(s_o), max(1, math.ceil(cfg.o_hard_frac * len(s_o))))
            s_o_hard = torch.topk(s_o, k_o, largest=True).values
            z_ao_a = q_u[is_a, 0] - q_u[is_a, 2]
            z_ao_o = q_u[is_o, 0] - q_u[is_o, 2]
            knee_ao = 0.7 * _pairwise_margin_softplus(s_a_low, s_o_hard, cfg.knee_ao_margin, cfg.softplus_beta) + 0.3 * _pairwise_margin_softplus(torch.topk(z_ao_a, k_a, largest=False).values, torch.topk(z_ao_o, k_o, largest=True).values, cfg.knee_ao_margin, cfg.softplus_beta)
            rank_ao = _pairwise_margin_softplus(s_a, s_o, cfg.rank_ao_margin, cfg.softplus_beta)
            extra_mean = extra_mean + cfg.w_knee_ao * knee_ao + cfg.w_rank_ao * rank_ao
        if torch.any(is_n):
            s_n = s_raw[is_n]
            k_n = min(len(s_n), max(1, math.ceil(cfg.n_hard_frac * len(s_n))))
            s_n_hard = torch.topk(s_n, k_n, largest=True).values
            knee_an = _pairwise_margin_softplus(s_a_low, s_n_hard, cfg.knee_an_margin, cfg.softplus_beta)
            rank_an = _pairwise_margin_softplus(s_a, s_n, cfg.rank_an_margin, cfg.softplus_beta)
            extra_mean = extra_mean + cfg.w_knee_an * knee_an + cfg.w_rank_an * rank_an
    rhythm_sum = rhythm_sum + extra_mean * w_sum
    return (rhythm_sum, quality)

def ce_parts(logits, label, weight, head):
    usable = label != LABELS['U']
    af = label == LABELS['A']
    if head == 'stage1':
        per_row = F.binary_cross_entropy_with_logits(logits[:, 0], af.float(), reduction='none')
    else:
        rhythm_count = 3
        q = logits[:, :rhythm_count]
        norm = torch.logsumexp(q, dim=1)
        target = label.clamp(max=2)
        selected = q.gather(1, target[:, None])[:, 0]
        selected = torch.where(label == LABELS['X'], torch.logsumexp(q[:, 1:], dim=1), selected)
        per_row = norm - selected
    rhythm = (per_row * weight * usable).sum()
    quality = logits.new_zeros(())
    if head == 'joint':
        log_odds = logits[:, -1] - torch.logsumexp(logits[:, :-1], dim=1)
        quality = F.binary_cross_entropy_with_logits(log_odds, (~usable).float(), weight=weight, reduction='sum')
    return (rhythm, quality)
