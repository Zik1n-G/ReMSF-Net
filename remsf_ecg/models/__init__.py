import hashlib
import math
from copy import deepcopy
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from .compact import CMSNet
from .inception import InceptionTime1DTiny,Folded
from .periodic import EPCPre,EPCPost
from .remsf import ReMSFNet

MODELS={'ReMSF-Net':ReMSFNet,'CMS-Net':CMSNet,'EPC-Pre':EPCPre,'EPC-Post':EPCPost,
'InceptionTime-1D-Tiny':InceptionTime1DTiny}

def build(name,stage=3,seed=None):
    if name=='InceptionTime-1D-Tiny':
        return InceptionTime1DTiny('stage1' if stage==1 else 'joint')
    model=MODELS[name](outputs=1 if stage==1 else 4)
    if seed is not None:
        for key,layer in model.named_modules():
            if isinstance(layer,nn.Conv1d) and layer.weight.requires_grad:
                tag=f"{seed}:{key}:{list(layer.weight.shape)}".encode()
                rng=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(tag).digest()[:8],"little"))
                limit=1/math.sqrt(layer.weight.shape[1]*layer.kernel_size[0]/(1 if name=="CMS-Net" else layer.groups))
                with torch.no_grad():
                    layer.weight.uniform_(-limit,limit,generator=rng)
                    if layer.bias is not None:
                        layer.bias.uniform_(-limit,limit,generator=rng)
    return model

def fold(model):
    if isinstance(model,InceptionTime1DTiny):
        deploy=Folded(model).eval()
        deploy.stem[0]=fuse_conv_bn_eval(*deploy.stem[0])
        for block in deploy.blocks:
            block.shortcut=fuse_conv_bn_eval(*block.shortcut)
        return deploy
    deploy=deepcopy(model).eval()
    deploy.switch_to_deploy()
    return deploy.eval()

def load_checkpoint(path):
    state=torch.load(path,map_location="cpu",weights_only=True)
    info=state["contract"]
    model=build(info["name"], info["stage"])
    model.load_state_dict(state["model"])
    return model,info
