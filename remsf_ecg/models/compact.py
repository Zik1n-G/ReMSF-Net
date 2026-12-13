import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

class FoldedInceptionModule(nn.Module):

    def __init__(self, channels: int, bottleneck: int=16, kernels=(7, 15, 31)):
        super().__init__()
        self.reduce = nn.Conv1d(channels, bottleneck, 1, bias=False)
        self.paths = nn.ModuleList((nn.Conv1d(bottleneck, 16, k, padding=k // 2, bias=False) for k in kernels))
        self.pool = nn.MaxPool1d(3, 1, 1)
        self.pw = nn.Conv1d(channels, 16, 1, bias=False)
        self.norm = nn.BatchNorm1d(64)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.reduce(x)
        out = torch.cat([p(r) for p in self.paths] + [self.pw(self.pool(x))], dim=1)
        return self.act(self.norm(out))

    def fold(self) -> None:
        if isinstance(self.norm, nn.Identity):
            return
        norm = self.norm
        for i, conv in enumerate([*self.paths, self.pw]):
            part = nn.BatchNorm1d(16, eps=norm.eps).eval()
            region = slice(16 * i, 16 * (i + 1))
            with torch.no_grad():
                for attr in ('weight', 'bias', 'running_mean', 'running_var'):
                    getattr(part, attr).copy_(getattr(norm, attr)[region])
            terminal = fuse_conv_bn_eval(conv, part)
            if i < len(self.paths):
                self.paths[i] = terminal
            else:
                self.pw = terminal
        self.norm = nn.Identity()

class ReLUCompander1d(nn.Module):

    def __init__(self, tau: float=1.5, learnable: bool=False):
        super().__init__()
        self.tau = float(tau)
        self.split = nn.Conv1d(1, 2, 1, bias=True)
        self.combine = nn.Conv1d(2, 1, 1, bias=True)
        with torch.no_grad():
            self.split.weight.copy_(torch.tensor([[[1.0]], [[1.0]]]))
            self.split.bias.copy_(torch.tensor([self.tau, -self.tau]))
            self.combine.weight.copy_(torch.tensor([[[1.0], [-1.0]]]))
            self.combine.bias.copy_(torch.tensor([-self.tau]))
        if not learnable:
            for p in self.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.combine(F.relu(self.split(x)))

class CompandedZeroPhaseDualBandStem(nn.Module):

    def __init__(self, tau: float=1.5):
        super().__init__()
        self.compander = ReLUCompander1d(tau=tau, learnable=False)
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

class CMSNet(nn.Module):

    def __init__(self, outputs=4):
        super().__init__()
        self.stem = CompandedZeroPhaseDualBandStem(tau=2.5)
        self.stage1 = nn.Sequential(FoldedInceptionModule(16, bottleneck=16, kernels=(7, 15, 27)), FoldedInceptionModule(64, bottleneck=16, kernels=(7, 15, 27)))
        self.proj1 = nn.Sequential(nn.Conv1d(16, 64, 1, bias=False), nn.BatchNorm1d(64))
        self.act1 = nn.ReLU()
        self.down = nn.AvgPool1d(2, 2)
        self.stage2 = nn.Sequential(FoldedInceptionModule(64, bottleneck=16, kernels=(7, 15, 27)), FoldedInceptionModule(64, bottleneck=16, kernels=(7, 15, 27)))
        self.proj2 = nn.Sequential(nn.Conv1d(64, 64, 1, bias=False), nn.BatchNorm1d(64))
        self.act2 = nn.ReLU()
        self.readout = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Conv1d(64, outputs, 1)

    def forward(self, x):
        s = self.stem(x)
        h = self.down(self.act1(self.stage1(s) + self.proj1(s)))
        h = self.act2(self.stage2(h) + self.proj2(h))
        return self.head(self.readout(h)).flatten(1)

    def switch_to_deploy(self):
        for block in (*self.stage1, *self.stage2):
            block.fold()
