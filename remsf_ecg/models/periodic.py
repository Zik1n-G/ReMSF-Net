from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

def _fuse_seq_conv_bn(seq: nn.Module) -> nn.Module:
    if isinstance(seq, nn.Sequential) and len(seq) == 2 and isinstance(seq[0], nn.Conv1d) and isinstance(seq[1], nn.BatchNorm1d):
        return fuse_conv_bn_eval(seq[0].eval(), seq[1].eval())
    if isinstance(seq, nn.Sequential) and len(seq) == 3 and isinstance(seq[0], nn.Conv1d) and isinstance(seq[1], nn.BatchNorm1d):
        return nn.Sequential(fuse_conv_bn_eval(seq[0].eval(), seq[1].eval()), seq[2])
    return seq

class ReLUCompander1d(nn.Module):

    def __init__(self, tau: float=2.5):
        super().__init__()
        self.tau = float(tau)
        self.split = nn.Conv1d(1, 2, 1, bias=True)
        self.combine = nn.Conv1d(2, 1, 1, bias=True)
        with torch.no_grad():
            self.split.weight.copy_(torch.tensor([[[1.0]], [[1.0]]]))
            self.split.bias.copy_(torch.tensor([self.tau, -self.tau]))
            self.combine.weight.copy_(torch.tensor([[[1.0], [-1.0]]]))
            self.combine.bias.copy_(torch.tensor([-self.tau]))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.combine(F.relu(self.split(x)))

class CompandedZeroPhaseDualBandStem(nn.Module):

    def __init__(self, tau: float=2.5):
        super().__init__()
        self.compander = ReLUCompander1d(tau=tau)
        self.lpf5 = nn.Conv1d(1, 1, 5, stride=1, padding=2, bias=False)
        with torch.no_grad():
            self.lpf5.weight.fill_(0.2)
        self.lpf5.weight.requires_grad_(False)
        self.lp_conv = nn.Sequential(nn.Conv1d(1, 8, 15, stride=4, padding=7, bias=False), nn.BatchNorm1d(8), nn.ReLU(), nn.AvgPool1d(5, 5))
        self.hp_conv = nn.Sequential(nn.Conv1d(1, 8, 15, stride=4, padding=7, bias=False), nn.BatchNorm1d(8), nn.ReLU(), nn.MaxPool1d(5, 5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lp = self.lp_conv(self.lpf5(self.compander(x)))
        hp = self.hp_conv(x)
        return torch.cat([lp, hp], dim=1)

class RepConvBranch1d(nn.Module):

    def __init__(self, channels: int=16, k_main: int=15, k_sub: int=7, sub_groups: int=4):
        super().__init__()
        assert k_main % 2 == 1 and k_sub % 2 == 1 and (k_sub < k_main)
        self.channels = channels
        self.k_main = k_main
        self.k_sub = k_sub
        self.sub_groups = sub_groups
        self.main = nn.Conv1d(channels, channels, k_main, padding=k_main // 2, bias=False)
        self.sub = nn.Conv1d(channels, channels, k_sub, padding=k_sub // 2, groups=sub_groups, bias=False)
        with torch.no_grad():
            self.sub.weight.mul_(0.5)
        self.bn = nn.BatchNorm1d(channels)
        self.fused_conv: nn.Conv1d | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused_conv is not None:
            return self.fused_conv(x)
        return self.bn(self.main(x) + self.sub(x))

    @torch.no_grad()
    def fold(self) -> nn.Conv1d:
        if self.fused_conv is not None:
            return self.fused_conv
        merged = deepcopy(self.main).eval().double()
        sub_w = self.sub.weight.detach().double().clone()
        offset = (self.k_main - self.k_sub) // 2
        g_out = self.channels // self.sub_groups
        g_in = self.channels // self.sub_groups
        for g in range(self.sub_groups):
            r0, c0 = (g * g_out, g * g_in)
            merged.weight[r0:r0 + g_out, c0:c0 + g_in, offset:offset + self.k_sub].add_(sub_w[r0:r0 + g_out])
        bn_d = deepcopy(self.bn).eval().double()
        self.fused_conv = fuse_conv_bn_eval(merged, bn_d).to(self.main.weight.dtype)
        self.main = None
        self.sub = None
        self.bn = None
        return self.fused_conv

class RepFoldedInceptionBlock(nn.Module):

    def __init__(self, in_ch: int, bottleneck: int=16, kernels: tuple[int, int, int]=(5, 13, 25), sub_kernels: tuple[int, int, int] | None=(3, 7, 15), always_project: bool=True):
        super().__init__()
        self.use_bottleneck = always_project or in_ch > bottleneck
        self.reduce: nn.Module = nn.Sequential(nn.Conv1d(in_ch, bottleneck, 1, bias=False), nn.BatchNorm1d(bottleneck)) if self.use_bottleneck else nn.Identity()
        b_ch = bottleneck if self.use_bottleneck else in_ch
        if sub_kernels is not None:
            self.paths = nn.ModuleList([RepConvBranch1d(b_ch, k_m, k_s, sub_groups=4) for k_m, k_s in zip(kernels, sub_kernels)])
        else:
            self.paths = nn.ModuleList([nn.Sequential(nn.Conv1d(b_ch, bottleneck, k_m, padding=k_m // 2, bias=False), nn.BatchNorm1d(bottleneck)) for k_m in kernels])
        self.pool = nn.MaxPool1d(3, stride=1, padding=1)
        self.pw: nn.Module = nn.Sequential(nn.Conv1d(in_ch, bottleneck, 1, bias=False), nn.BatchNorm1d(bottleneck))
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.reduce(x)
        outs = [p(z) for p in self.paths]
        outs.append(self.pw(self.pool(x)))
        return self.act(torch.cat(outs, dim=1))

    @torch.no_grad()
    def fold(self) -> None:
        if self.use_bottleneck:
            self.reduce = _fuse_seq_conv_bn(self.reduce)
        for i, p in enumerate(self.paths):
            if isinstance(p, RepConvBranch1d):
                self.paths[i] = p.fold()
            else:
                self.paths[i] = _fuse_seq_conv_bn(p)
        self.pw = _fuse_seq_conv_bn(self.pw)

class BeatPeriodicity16(nn.Module):

    def __init__(self, in_ch: int=64, lags: tuple[int, ...]=(2, 3, 4, 5, 6, 8, 10)):
        super().__init__()
        assert len(lags) == 7
        self.lags = lags
        max_k = max(lags) + 1
        self.env: nn.Module = nn.Sequential(nn.Conv1d(in_ch, 16, 1, bias=False), nn.BatchNorm1d(16), nn.ReLU())
        self.amdf_conv = nn.Conv1d(16, 16, max_k, padding=0, bias=False)
        with torch.no_grad():
            self.amdf_conv.weight.zero_()
            for idx, lag in enumerate(lags):
                ch_src = 2 * idx
                self.amdf_conv.weight[2 * idx, ch_src, 0] = 1.0
                self.amdf_conv.weight[2 * idx, ch_src, lag] = -1.0
                self.amdf_conv.weight[2 * idx + 1, ch_src, 0] = -1.0
                self.amdf_conv.weight[2 * idx + 1, ch_src, lag] = 1.0
                self.amdf_conv.weight[2 * idx, ch_src + 1, 0] = 0.5
                self.amdf_conv.weight[2 * idx, ch_src + 1, lag] = -0.5
                self.amdf_conv.weight[2 * idx + 1, ch_src + 1, 0] = -0.5
                self.amdf_conv.weight[2 * idx + 1, ch_src + 1, lag] = 0.5
            for c in range(8):
                self.amdf_conv.weight[14, c, 0] = 0.125
                self.amdf_conv.weight[15, 8 + c, 0] = 0.125
        self.amdf_conv.weight.requires_grad_(False)
        self.act = nn.ReLU()
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.proj: nn.Module = nn.Sequential(nn.Conv1d(16, 16, 1, bias=False), nn.BatchNorm1d(16), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.env(x)
        return self.proj(self.gap(self.act(self.amdf_conv(e))))

    @torch.no_grad()
    def fold(self) -> None:
        self.env = _fuse_seq_conv_bn(self.env)
        self.proj = _fuse_seq_conv_bn(self.proj)

class EPCPre(nn.Module):

    def __init__(self, outputs: int=4, tau: float=2.5, stage2_kernels: tuple[int, int, int]=(7, 15, 25), stage2_sub_kernels: tuple[int, int, int]=(3, 9, 17), head_dropout: float=0.12):
        super().__init__()
        self.stem = CompandedZeroPhaseDualBandStem(tau=tau)
        self.stage1 = nn.Sequential(RepFoldedInceptionBlock(16, bottleneck=16, kernels=(5, 13, 25), sub_kernels=(3, 7, 15), always_project=False), RepFoldedInceptionBlock(64, bottleneck=16, kernels=(5, 13, 25), sub_kernels=(3, 7, 15), always_project=True))
        self.proj1: nn.Module = nn.Sequential(nn.Conv1d(16, 64, 1, bias=False), nn.BatchNorm1d(64))
        self.act1 = nn.ReLU()
        self.morph18: nn.Module = nn.Sequential(nn.Conv1d(64, 16, 1, bias=False), nn.BatchNorm1d(16), nn.ReLU())
        self.morph_gap = nn.AdaptiveAvgPool1d(1)
        self.down = nn.AvgPool1d(2, 2)
        self.stage2 = nn.Sequential(RepFoldedInceptionBlock(64, bottleneck=16, kernels=stage2_kernels, sub_kernels=stage2_sub_kernels, always_project=True), RepFoldedInceptionBlock(64, bottleneck=16, kernels=stage2_kernels, sub_kernels=stage2_sub_kernels, always_project=True))
        self.proj2: nn.Module = nn.Sequential(nn.Conv1d(64, 64, 1, bias=False), nn.BatchNorm1d(64))
        self.act2 = nn.ReLU()
        self.seg_pool = nn.AvgPool1d(18, 18)
        self.rhy_gap = nn.AdaptiveAvgPool1d(1)
        self.burst_max = nn.MaxPool1d(5, 5)
        self.periodicity = BeatPeriodicity16(64, lags=(2, 3, 4, 5, 6, 8, 10))
        feat_ch = 16 + 64 + 64 + 16
        self.head_bn: nn.Module = nn.BatchNorm1d(feat_ch)
        self.head_drop: nn.Module = nn.Dropout(p=head_dropout) if head_dropout > 0.0 else nn.Identity()
        self.head = nn.Conv1d(feat_ch, outputs, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stem(x)
        h1 = self.act1(self.stage1(s) + self.proj1(s))
        m18 = self.morph_gap(self.morph18(h1))
        d1 = self.down(h1)
        h2 = self.act2(self.stage2(d1) + self.proj2(d1))
        s5 = self.seg_pool(h2)
        r_mean = self.rhy_gap(s5)
        r_burst = self.burst_max(s5)
        p9 = self.periodicity(h2)
        feat = torch.cat([m18, r_mean, r_burst, p9], dim=1)
        feat = self.head_drop(self.head_bn(feat))
        return self.head(feat).flatten(1)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.stem.lp_conv = nn.Sequential(fuse_conv_bn_eval(self.stem.lp_conv[0].eval(), self.stem.lp_conv[1].eval()), self.stem.lp_conv[2], self.stem.lp_conv[3])
        self.stem.hp_conv = nn.Sequential(fuse_conv_bn_eval(self.stem.hp_conv[0].eval(), self.stem.hp_conv[1].eval()), self.stem.hp_conv[2], self.stem.hp_conv[3])
        for blk in list(self.stage1) + list(self.stage2):
            blk.fold()
        self.proj1 = _fuse_seq_conv_bn(self.proj1)
        self.proj2 = _fuse_seq_conv_bn(self.proj2)
        self.morph18 = _fuse_seq_conv_bn(self.morph18)
        self.periodicity.fold()
        self.head_drop = nn.Identity()
        if isinstance(self.head_bn, nn.BatchNorm1d):
            bn = self.head_bn.eval()
            scale = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
            shift = bn.bias.double() - bn.running_mean.double() * scale
            w_orig = self.head.weight.detach().double().clone()
            b_orig = self.head.bias.detach().double().clone()
            new_w = (w_orig * scale.view(1, -1, 1)).to(self.head.weight.dtype)
            new_b = (b_orig + w_orig.squeeze(-1) @ shift).to(self.head.bias.dtype)
            self.head.weight.copy_(new_w)
            self.head.bias.copy_(new_b)
            self.head_bn = nn.Identity()

class EPCPost(EPCPre):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stem(x)
        h1 = self.act1(self.stage1(s) + self.proj1(s))
        m18 = self.morph18(self.morph_gap(h1))
        d1 = self.down(h1)
        h2 = self.act2(self.stage2(d1) + self.proj2(d1))
        s5 = self.seg_pool(h2)
        r_mean = self.rhy_gap(s5)
        r_burst = self.burst_max(s5)
        p9 = self.periodicity(h2)
        feat = torch.cat([m18, r_mean, r_burst, p9], dim=1)
        feat = self.head_drop(self.head_bn(feat))
        return self.head(feat).flatten(1)
