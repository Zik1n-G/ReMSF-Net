from copy import deepcopy
import torch
from torch import Tensor, nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
HEAD_LOGITS = {'stage1': ('AF',), 'joint': ('AF', 'N', 'O', 'U')}

def _conv_norm(channels_in: int, channels_out: int, kernel: int, stride: int=1, *, groups: int=1) -> nn.Sequential:
    return nn.Sequential(nn.Conv1d(channels_in, channels_out, kernel, stride=stride, padding=kernel // 2, groups=groups, bias=False), nn.BatchNorm1d(channels_out))

class _Baseline(nn.Module):

    def __init__(self, feature_dim: int, head: str) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.head_code = head
        self.logit_labels = HEAD_LOGITS[head]
        self.head = self._make_head(len(self.logit_labels))

    def _make_head(self, outputs: int) -> nn.Module:
        return nn.Linear(self.feature_dim, outputs)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.forward_features(x))

class _InceptionModule(nn.Module):

    def __init__(self, channels_in: int) -> None:
        super().__init__()
        self.bottleneck = nn.Conv1d(channels_in, 10, 1, bias=False)
        self.branches = nn.ModuleList((nn.Conv1d(10, 16, kernel, padding=kernel // 2, bias=False) for kernel in (9, 19, 39)))
        self.pool_branch = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(channels_in, 16, 1, bias=False))
        self.norm = nn.BatchNorm1d(64)
        self.activation = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        reduced = self.bottleneck(x)
        branches = [branch(reduced) for branch in self.branches]
        branches.append(self.pool_branch(x))
        return self.activation(self.norm(torch.cat(branches, dim=1)))

class _InceptionResidual(nn.Module):

    def __init__(self, channels_in: int) -> None:
        super().__init__()
        self.modules_path = nn.Sequential(_InceptionModule(channels_in), _InceptionModule(64), _InceptionModule(64))
        self.shortcut = _conv_norm(channels_in, 64, 1)
        self.activation = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.modules_path(x) + self.shortcut(x))

class InceptionTime1DTiny(_Baseline):

    def __init__(self, head: str='joint') -> None:
        super().__init__(64, head)
        self.stem = nn.Sequential(_conv_norm(1, 16, 15, 4), nn.ReLU(), nn.MaxPool1d(4))
        self.blocks = nn.Sequential(_InceptionResidual(16), _InceptionResidual(64))
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward_features(self, x: Tensor) -> Tensor:
        return self.pool(self.blocks(self.stem(x))).flatten(1)

class Folded(nn.Module):

    def __init__(self, model):
        super().__init__()
        copy = deepcopy(model).eval()
        self.stem = copy.stem
        self.blocks = copy.blocks
        self.pool = copy.pool
        self.head = nn.Conv1d(64, 4, 1)
        self.channel_scales = {}
        with torch.no_grad():
            self.head.weight.copy_(copy.head.weight[:, :, None])
            self.head.bias.copy_(copy.head.bias)
            for group_id, group in enumerate(self.blocks):
                for i, m in enumerate(group.modules_path):
                    norm = m.norm
                    gain = norm.weight / torch.sqrt(norm.running_var + norm.eps)
                    self.channel_scales[f'{group_id}.{i}'] = gain.tolist()
                    for j, conv in enumerate([*m.branches, m.pool_branch[1]]):
                        part = nn.BatchNorm1d(16, eps=norm.eps).eval()
                        for attr in ('running_mean', 'running_var', 'bias', 'weight'):
                            getattr(part, attr).copy_(getattr(norm, attr)[16 * j:16 * (j + 1)])
                        merged = fuse_conv_bn_eval(conv, part)
                        if j < 3:
                            m.branches[j] = merged
                        else:
                            m.pool_branch[1] = merged
                    m.norm = nn.Identity()

    def forward(self, x):
        return self.head(self.pool(self.blocks(self.stem(x)))).flatten(1)
