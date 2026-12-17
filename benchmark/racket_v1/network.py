"""Inference-only RacketVision RTMDet-M / RTMPose-M (tennis).
Official inference configuration, torch operations, no training code or pickle.
The OpenMMLab top-down affine and SimCC coordinates refer to the source pixels.
"""
from pathlib import Path
import math

import cv2
import numpy as np
import torch
from torch.nn import functional as F

WEIGHTS = Path(__file__).resolve().parents[2] / 'models' / 'racketpose'
NAMES = ['top', 'bottom', 'handle', 'left', 'right']
TENNIS = 2
THRESHOLD = 0.30


class Tower:
    """Fixed CSPNeXt P5 graph. Fold frozen BN into each convolution in FP32."""

    def __init__(self, arrays, device):
        layers = {k: torch.from_numpy(v) for k, v in arrays.items()}
        self.weights = {}
        for key in list(layers):
            if key.endswith('.conv.weight'):
                name = key.removesuffix('.conv.weight')
                def bn(k):
                    return layers.pop(name + '.bn.' + k)
                scale = bn('weight') / (bn('running_var') + 1e-5).sqrt()
                bias = bn('bias') - bn('running_mean') * scale
                bn('num_batches_tracked')
                self.weights[name + '.weight'] = layers.pop(key) * scale[:, None, None, None]
                self.weights[name + '.bias'] = bias
        self.weights.update(layers)
        self.weights = {k: (v.contiguous(memory_format=torch.channels_last) if v.ndim == 4 else v).to(device)
                        for k, v in self.weights.items()}
        self.used = set()

    def __getitem__(self, key):
        self.used.add(key)
        return self.weights[key]

    def conv(self, name, x, stride=1, *, linear=False):
        kernel = self[name + '.weight']
        y = F.conv2d(x, kernel, self[name + '.bias'], stride, kernel.size(2)//2,
                     groups=x.size(1)//kernel.size(1))
        return y if linear else F.silu(y, inplace=True)

    def csp(self, name, x, blocks, residual=False, attention=False):
        y = self.conv(name + '.main_conv', x)
        for i in range(blocks):
            b = f'{name}.blocks.{i}'
            z = self.conv(b + '.conv1', y)
            z = self.conv(b + '.conv2.depthwise_conv', z)
            z = self.conv(b + '.conv2.pointwise_conv', z)
            y = y + z if residual else z
        y = torch.cat((y, self.conv(name + '.short_conv', x)), dim=1)
        if attention:
            gate = self.conv(name + '.attention.fc', y.mean((2, 3), keepdim=True), linear=True)
            y = y * F.hardsigmoid(gate)
        return self.conv(name + '.final_conv', y)

    def backbone(self, x):
        for i in range(3):
            x = self.conv('backbone.stem.' + str(i), x, 2 if i == 0 else 1)
        features = []
        for i, count in enumerate((2, 4, 4, 2), 1):
            prefix = f'backbone.stage{i}.'
            x = self.conv(prefix + '0', x, 2)
            if i == 4:
                x = self.conv(prefix + '1.conv1', x)
                scales = [F.max_pool2d(x, k, 1, k//2) for k in (5, 9, 13)]
                x = self.conv(prefix + '1.conv2', torch.cat([x, *scales], 1))
            x = self.csp(prefix + ('2' if i == 4 else '1'), x, count, i != 4, True)
            if i >= 2:
                features.append(x)
        return features

    def detection(self, x):
        pyramid = self.backbone(x)
        for j in range(2):
            pyramid[2-j] = self.conv(f'neck.reduce_layers.{j}', pyramid[2-j])
            up = F.interpolate(pyramid[2-j], scale_factor=2, mode='nearest')
            pyramid[1-j] = self.csp(f'neck.top_down_blocks.{j}', torch.cat([up, pyramid[1-j]], 1), 2)
        for j in range(2):
            down = self.conv(f'neck.downsamples.{j}', pyramid[j], 2)
            pyramid[j+1] = self.csp(f'neck.bottom_up_blocks.{j}', torch.cat([down, pyramid[j+1]], 1), 2)
        scores, boxes = [], []
        for j, stride in enumerate((8, 16, 32)):
            y = self.conv(f'neck.out_convs.{j}', pyramid[j])
            def head(task):
                z = self.conv(f'bbox_head.{task}_convs.{j}.0', y)
                z = self.conv(f'bbox_head.{task}_convs.{j}.1', z)
                return self.conv(f'bbox_head.rtm_{task}.{j}', z, linear=True)
            scores.append(head('cls')[:, TENNIS].flatten(1).sigmoid())
            delta = head('reg').permute(0, 2, 3, 1).exp() * stride
            gy, gx = torch.meshgrid(torch.arange(y.shape[2], device=x.device),
                                    torch.arange(y.shape[3], device=x.device), indexing='ij')
            origin = torch.stack([gx, gy], -1) * stride
            rect = torch.cat([origin - delta[..., :2], origin + delta[..., 2:]], -1)
            boxes.append(rect.flatten(1, 2))
        scores = torch.cat(scores, 1)
        boxes = torch.cat(boxes, 1)
        matches = torch.nonzero(scores >= THRESHOLD)
        b, i = matches.unbind(1)
        return torch.cat([b[:, None], scores[b, i, None], boxes[b, i]], 1).cpu().numpy()

    def pose(self, x):
        def norm(y, name):
            rms = torch.linalg.vector_norm(y, dim=-1, keepdim=True) / math.sqrt(y.size(-1))
            return y / rms.clamp_min(1e-5) * self[name + '.g']
        z = self.backbone(torch.cat((x, x.flip(-1)), 0))[-1]
        y = self.conv('head.final_layer', z, linear=True).flatten(2)
        y = F.linear(norm(y, 'head.mlp.0'), self['head.mlp.1.weight'])
        uv = F.silu(F.linear(norm(y, 'head.gau.ln'), self['head.gau.uv.weight']))
        u, v, base = uv.split([512, 512, 128], dim=2)
        q, k = (base.unsqueeze(2) * self['head.gau.gamma'] + self['head.gau.beta']).unbind(2)
        gate = F.relu(q @ k.transpose(-1, -2) / math.sqrt(128)).square()
        y = y * self['head.gau.res_scale.scale'] + F.linear(u * (gate @ v), self['head.gau.o.weight'])
        def axis(name):
            a, b = F.linear(y, self[f'head.cls_{name}.weight']).chunk(2, dim=0)
            b = b[:, [0, 1, 2, 4, 3]]
            return ((a + (b.flip(-1) if name == 'x' else b)) * .5).max(-1)
        sx, px = axis('x')
        sy, py = axis('y')
        score = torch.minimum(sx, sy)
        return torch.stack([px/2, py/2, score], -1).cpu().numpy()

    def check(self):
        unused = self.weights.keys() - self.used
        if unused:
            raise RuntimeError(f'Parameters unused: {unused}')


def select(candidates, width, height, rw, rh):
    """Class-specific NMS in resized pixels, then top four tennis rackets."""
    kept = []
    for _, score, x1, y1, x2, y2 in sorted(candidates, key=lambda v: -v[1]):
        x1, y1 = max(0., x1)*width/rw, max(0., y1)*height/rh
        x2, y2 = min(x2, rw)*width/rw, min(y2, rh)*height/rh
        area = (x2-x1)*(y2-y1)
        if x2 <= x1 or y2 <= y1 or area >= .5*width*height:
            continue
        for a, b, c, d, _ in kept:
            overlap = max(0,min(c,x2)-max(a,x1))*max(0,min(d,y2)-max(b,y1))
            if overlap / (area + (c-a)*(d-b) - overlap) > .6:
                break
        else:
            kept.append(tuple(map(float, (x1,y1,x2,y2,score))))
            if len(kept) == 4:
                break
    return kept


class RacketPose:
    def __init__(self, weights=WEIGHTS, device='cuda'):
        self.device = device
        for name in ('det', 'pose'):
            with np.load(weights / (name + '.npz'), allow_pickle=False) as src:
                setattr(self, name, Tower(src, device))
        self.mean = torch.tensor([103.53,116.28,123.675], device=device)
        self.std = torch.tensor([57.375,57.12,58.395], device=device)

    def tensor(self, batch, rgb=False):
        x = torch.from_numpy(np.stack(batch)).to(self.device)
        x = (x - self.mean) / self.std
        return (x.flip(-1) if rgb else x).permute(0,3,1,2)

    @torch.inference_mode()
    def predict(self, frames):
        h,w = frames[0].shape[:2]
        ratio = 640 / max(w,h)
        rw,rh = int(w*ratio+.5),int(h*ratio+.5)
        batch = [cv2.copyMakeBorder(cv2.resize(im, (rw,rh)), 0,640-rh,0,640-rw,
                                    cv2.BORDER_CONSTANT, value=(114,114,114)) for im in frames]
        rows = self.det.detection(self.tensor(batch))
        self.det.check()
        output = [[] for _ in frames]
        crops, meta = [], []
        for n, frame in enumerate(frames):
            for box in select(rows[rows[:,0]==n], w,h,rw,rh):
                x1,y1,x2,y2,score = box
                side = max(x2-x1,y2-y1) * 1.25
                center = np.array([(x1+x2)*.5,(y1+y2)*.5])
                k = 256 / side
                affine = np.array([[k,0,128-center[0]*k], [0,k,128-center[1]*k]], np.float64)
                crops.append(cv2.warpAffine(frame, affine, (256,256), flags=cv2.INTER_LINEAR))
                meta.append((n,center,side,box))
        if crops:
            coords = self.pose.pose(self.tensor(crops, rgb=True))
            self.pose.check()
            for (n,center,side,box), xy in zip(meta,coords):
                xy[:,:2] = (xy[:,:2]/256 - .5) * side + center
                if not np.isfinite(xy).all():
                    raise ValueError('Nonfinite SimCC predictions')
                output[n].append(dict(bbox=[round(x,3) for x in box[:4]], score=round(box[4],6),
                                      points=[[round(float(a),3),round(float(b),3),round(float(c),6)]
                                              for a,b,c in xy]))
        return output
