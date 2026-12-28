"""tagging-guide's variable-size taggers `tr`, `part` and `slim`: Transformer, ParT and L-GATr-slim.

`size` scales width, depth and heads together, by about a factor 5 in parameters per step. All three
read the logit from a global token and compute the seven features from float64 momenta. Same initial
weights, logits and gradients as tagging-guide's wrappers without canonicalize_boost, lightcone and AMP,
and with the mix_streams option that is off by default there (verified bit for bit).
"""

from __future__ import annotations

import torch
from lgatr.nets.slim import LGATrSlim
from lloca.backbone.particletransformer import ParticleTransformer
from lloca.backbone.transformer_v2 import Transformer
from lloca.framesnet.frames import Frames
from torch import nn
from torch.nn import functional as F

from jetkd.data import JetBatch
from jetkd.features import tagging_features
from jetkd.models.inputs import add_global_token, attention_mask, pack

SIZES = (-1, -2, -3, -4)   # the sizes tagging-guide tuned; 250k, 43k, 8k and 1.5k parameters

UNITS = 20.0   # GeV, for the four-momenta in L-GATr-slim
# beams along z, y and x, and time, scaled by tagging-guide's data.spurion_scale; UNITS divides them too
SPURIONS = ((0.1, 0.0, 0.0, 0.1), (0.1, 0.0, 0.1, 0.0), (0.1, 0.1, 0.0, 0.0), (0.1, 0.0, 0.0, 0.0))


def blocks_and_heads(size: int) -> tuple[int, int]:
    return round(3 * 2 ** ((size + 3) / 2)), max(1, round(min(2 ** (3 + size // 2), 2 ** (size + 4))))


def attention_reps(size: int, heads: int) -> str:
    """Channels per head; with identity frames only their total matters."""
    return f"{max(4, round(2 ** (size + 6) / heads))}x0n+{round(2 ** (size + 4) / heads)}x1n"


def embed(p4: torch.Tensor):
    """Padded jets to float64 momenta, the seven features and a mask, without `inputs.embed`'s mass regulator."""
    p4 = p4.double()
    mask = (p4.abs() > 1e-5).any(dim=-1)
    n = int(mask.sum(dim=-1).max())
    p4, mask = p4[:, :n], mask[:, :n]
    p4 = p4 * mask.unsqueeze(-1)
    feats = tagging_features(p4, p4.sum(dim=1, keepdim=True).expand_as(p4))
    feats[~mask] = 0.0
    return p4, feats.float(), mask


def identity_frames(x: torch.Tensor) -> Frames:
    return Frames(is_identity=True, device=x.device, dtype=x.dtype, shape=x.shape[:-1])


class SizedTransformer(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        blocks, heads = blocks_and_heads(size)
        self.net = Transformer(in_channels=8, attn_reps=attention_reps(size, heads), out_channels=1,
                               num_blocks=blocks, num_heads=heads, mlp_factor=2)

    def forward(self, batch: JetBatch) -> torch.Tensor:
        _, feats, mask = embed(batch.p4)
        [x], jet, ptr = pack(mask, feats)
        _, x, jet, first = add_global_token(x, x, jet, ptr)
        x = x.unsqueeze(0)
        out = self.net(inputs=x, frames=identity_frames(x), **attention_mask(jet, x.dtype))
        return out.squeeze(0)[first, 0]


class SizedParT(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        blocks, heads = blocks_and_heads(size)
        self.net = ParticleTransformer(
            input_dim=7, num_classes=1, attn_reps=attention_reps(size, heads), num_heads=heads,
            pair_embed_dims=[2 ** (size + 6)] * 3, num_layers=blocks, num_cls_layers=0,
            include_global_token=True, ffn_ratio=2, embed_dims=[], use_plain_embed=True, trim=False,
            use_pre_activation_pair=False, normalize_input=True, pair_input_dim=4, version=3,
            block_params=dict(drop_path_rate=0.0))

    def forward(self, batch: JetBatch) -> torch.Tensor:
        p4, feats, mask = embed(batch.p4)
        v = p4.float()[..., [1, 2, 3, 0]]   # ParT takes (px, py, pz, E)
        out = self.net(x=feats.transpose(1, 2), frames=identity_frames(feats), v=v.transpose(1, 2),
                       mask=mask.unsqueeze(1).float())
        return out[:, 0]


class SizedLGATrSlim(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        blocks, heads = blocks_and_heads(size)
        self.net = LGATrSlim(num_blocks=blocks, in_v_channels=1, out_v_channels=0,
                             hidden_v_channels=2 ** (size + 5), in_s_channels=8, out_s_channels=1,
                             hidden_s_channels=2 ** (size + 7), num_heads=heads, mlp_ratio=2,
                             attn_ratio=1, mix_streams=True)

    def forward(self, batch: JetBatch) -> torch.Tensor:
        p4, feats, mask = embed(batch.p4)
        n = len(SPURIONS)   # spurions go in front of each jet, with zero features
        p4 = torch.cat([p4.new_tensor(SPURIONS).expand(len(p4), -1, -1), p4], dim=1)
        feats, mask = F.pad(feats, (0, 0, n, 0)), F.pad(mask, (n, 0), value=True)
        [v, s], jet, ptr = pack(mask, (p4 / UNITS).unsqueeze(2).float(), feats)
        v, s, jet, first = add_global_token(v, s, jet, ptr)
        _, out = self.net(v.unsqueeze(0), s.unsqueeze(0), **attention_mask(jet, s.dtype))
        return out.squeeze(0)[first, 0]
