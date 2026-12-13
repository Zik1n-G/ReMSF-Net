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
        merged = deepcopy(self.main).eval()
        offset = (self.k_main - self.k_sub) // 2
        g_out = self.channels // self.sub_groups
        g_in = self.channels // self.sub_groups
        for g in range(self.sub_groups):
            r0, c0 = (g * g_out, g * g_in)
            merged.weight[r0:r0 + g_out, c0:c0 + g_in, offset:offset + self.k_sub].add_(self.sub.weight[r0:r0 + g_out])
        self.fused_conv = fuse_conv_bn_eval(merged, self.bn.eval())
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

class CleanBurstMaxReadout(nn.Module):

    def __init__(self, in_ch: int=64, seg_len: int=18):
        super().__init__()
        self.seg_pool = nn.AvgPool1d(seg_len, seg_len)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.burst_max = nn.MaxPool1d(5, 5)
        self.out_ch = 2 * in_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s5 = self.seg_pool(x)
        return torch.cat([self.gap(s5), self.burst_max(s5)], dim=1)

class ReMSFNet(nn.Module):

    def __init__(self, outputs: int=4, tau: float=2.5):
        super().__init__()
        self.stem = CompandedZeroPhaseDualBandStem(tau=tau)
        self.stage1 = nn.Sequential(RepFoldedInceptionBlock(16, bottleneck=16, kernels=(5, 13, 25), sub_kernels=(3, 7, 15)), RepFoldedInceptionBlock(64, bottleneck=16, kernels=(5, 13, 25), sub_kernels=(3, 7, 15)))
        self.proj1: nn.Module = nn.Sequential(nn.Conv1d(16, 64, 1, bias=False), nn.BatchNorm1d(64))
        self.act1 = nn.ReLU()
        self.down = nn.AvgPool1d(2, 2)
        self.stage2 = nn.Sequential(RepFoldedInceptionBlock(64, bottleneck=16, kernels=(7, 17, 31), sub_kernels=(3, 9, 21)), RepFoldedInceptionBlock(64, bottleneck=16, kernels=(7, 17, 31), sub_kernels=(3, 9, 21)))
        self.proj2: nn.Module = nn.Sequential(nn.Conv1d(64, 64, 1, bias=False), nn.BatchNorm1d(64))
        self.act2 = nn.ReLU()
        self.readout = CleanBurstMaxReadout(64, seg_len=18)
        self.head_bn: nn.Module = nn.BatchNorm1d(self.readout.out_ch)
        self.head = nn.Conv1d(self.readout.out_ch, outputs, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stem(x)
        h1 = self.act1(self.stage1(s) + self.proj1(s))
        d1 = self.down(h1)
        h2 = self.act2(self.stage2(d1) + self.proj2(d1))
        feat = self.head_bn(self.readout(h2))
        return self.head(feat).flatten(1)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        self.stem.lp_conv = nn.Sequential(fuse_conv_bn_eval(self.stem.lp_conv[0].eval(), self.stem.lp_conv[1].eval()), self.stem.lp_conv[2], self.stem.lp_conv[3])
        self.stem.hp_conv = nn.Sequential(fuse_conv_bn_eval(self.stem.hp_conv[0].eval(), self.stem.hp_conv[1].eval()), self.stem.hp_conv[2], self.stem.hp_conv[3])
        for blk in list(self.stage1) + list(self.stage2):
            blk.fold()
        self.proj1 = _fuse_seq_conv_bn(self.proj1)
        self.proj2 = _fuse_seq_conv_bn(self.proj2)
        if isinstance(self.head_bn, nn.BatchNorm1d):
            bn = self.head_bn.eval()
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            shift = bn.bias - bn.running_mean * scale
            w_orig = self.head.weight.clone()
            self.head.weight.copy_(w_orig * scale.view(1, -1, 1))
            self.head.bias.copy_(self.head.bias + w_orig.squeeze(-1) @ shift)
            self.head_bn = nn.Identity()
