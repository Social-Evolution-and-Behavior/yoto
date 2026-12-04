"""Tag-classifier architectures and codeword decoding.

Runtime code: ``detect`` loads a checkpoint through here, so this module holds
the model definitions and the codebook scoring but nothing about training.
The training loop lives in :mod:`yoto.tuning.tag_classifier`.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np


def build_model(arch: str, n_classes: int, nbits: int = 36) -> Any:
    """Instantiate a classifier by name.

    Two families of head:

    ``*cnn``
        A plain ``n_classes``-way softmax over tag ids.
    ``bit*``
        ``nbits`` bit logits plus one "is a tag" logit.  The id comes from
        scoring those bits against the family's codebook, so the head knows
        nothing about which ids were printed and new ids cost no retraining.

    ``hires`` variants hold stride at 4 instead of 16: at 1.6 px per tag cell
    a stride-16 stack has thrown the payload away before the last block.

    The pretrained ``resnet*`` and ``timm:*`` backbones are gone: the 900k
    study measured them as losses, and keeping them would pull torchvision
    and timm into the runtime import path for architectures nothing picks.
    """
    if arch in {"smallcnn", "smallcnn-hires"}:
        return _tag_net()(n_classes, hires=arch.endswith("hires"))
    if arch in {"bitcnn", "bitcnn-hires"}:
        return _tag_net()(nbits + 1, hires=arch.endswith("hires"))
    if arch == "stn-bitcnn":
        return _stn_net()(nbits + 1)
    if arch == "stn-bitcnn-wide":
        return _stn_net()(nbits + 1, width=64)
    if arch == "stn-bitcnn-up":
        return _stn_net()(nbits + 1, upsample=2)
    if arch == "stn-cnn":
        # Same front end, plain id softmax: isolates what the transformer
        # buys from what the bit head buys.
        return _stn_net()(n_classes)
    raise ValueError(f"unknown arch {arch!r}")


def is_bit_arch(arch: str) -> bool:
    """Whether this architecture predicts code bits rather than ids."""
    return arch.startswith("bit") or arch.startswith("stn-bit")


_TAG_NET: Any = None
_STN_NET: Any = None


def _tag_net() -> Any:
    """Backbone + linear head, defined lazily so torch stays optional here."""
    global _TAG_NET
    if _TAG_NET is not None:
        return _TAG_NET

    import torch.nn as nn

    class TagNet(nn.Module):
        def __init__(self, n_out: int, width: int = 32, hires: bool = False) -> None:
            super().__init__()
            chans = [1, width, width * 2, width * 4, width * 8]
            # hires: only the first two blocks downsample, so the 6x6 payload
            # of a 19 px tag still spans several activations at the end.
            strides = [2, 2, 1, 1] if hires else [2, 2, 2, 2]
            blocks: list[nn.Module] = []
            for (cin, cout), stride in zip(zip(chans[:-1], chans[1:]), strides):
                blocks += [
                    nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                    nn.BatchNorm2d(cout),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(cout, cout, 3, stride=stride, padding=1, bias=False),
                    nn.BatchNorm2d(cout),
                    nn.ReLU(inplace=True),
                ]
            self.features = nn.Sequential(*blocks)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Linear(chans[-1], n_out)

        def forward(self, x):  # type: ignore[no-untyped-def]
            return self.head(self.pool(self.features(x)).flatten(1))

    _TAG_NET = TagNet
    return _TAG_NET


def _stn_net() -> Any:
    """Spatial transformer front end, then the same backbone.

    The localiser regresses an affine warp and resamples the crop to a
    canonical window.  This is the decoder's own first step -- find the tag,
    put it in a known frame -- learned instead of detected, so rotation and
    the 1-3 px box-centring error stop being nuisance variation the trunk has
    to memorise.
    """
    global _STN_NET
    if _STN_NET is not None:
        return _STN_NET

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    base = _tag_net()

    class STNTagNet(nn.Module):
        def __init__(self, n_out: int, width: int = 32, upsample: int = 1) -> None:
            super().__init__()
            self.upsample = upsample
            theta_out = nn.Linear(32, 6)
            self.loc = nn.Sequential(
                nn.Conv2d(1, 16, 3, stride=2, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(64, 32),
                nn.ReLU(inplace=True),
                theta_out,
            )
            # Start as the identity warp, or early training destroys the crop.
            theta_out.weight.data.zero_()
            theta_out.bias.data.copy_(
                torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32)
            )
            self.trunk = base(n_out, width=width, hires=True)

        def forward(self, x):  # type: ignore[no-untyped-def]
            # The localiser and the resample stay in fp32 even under bf16
            # autocast.  bf16 carries an 8-bit mantissa, so a sampling
            # coordinate near +/-1 is only good to ~0.4% -- about 0.1 px on a
            # 48 px crop, against tag cells that are ~1.6 px wide.  Everywhere
            # else the precision is irrelevant; here it is geometry.
            with torch.autocast("cuda", enabled=False):
                x = x.float()
                theta = self.loc(x).view(-1, 2, 3)
                if self.upsample > 1:
                    # Resample straight to a larger canonical window: the
                    # payload is 6x6 cells at ~1.6 px each, so the warp is
                    # where extra resolution is cheapest to buy.
                    n, c, h, w = x.shape
                    size = [n, c, h * self.upsample, w * self.upsample]
                else:
                    size = list(x.size())
                grid = F.affine_grid(theta, size, align_corners=False)
                warped = F.grid_sample(x, grid, align_corners=False)
            return self.trunk(warped)

    _STN_NET = STNTagNet
    return _STN_NET


def codebook_bits(family: str, n_ids: int) -> np.ndarray:
    """``(n_ids, nbits)`` float32 matrix of the family's codewords."""
    from yoto.tag_family import load_family

    fam = load_family(family)
    n = min(n_ids, fam.ncodes)
    bits = np.zeros((n, fam.nbits), np.float32)
    for i in range(n):
        code = fam.codes[i]
        for b in range(fam.nbits):
            bits[i, b] = (code >> (fam.nbits - 1 - b)) & 1
    return bits


class BitDecode(NamedTuple):
    """What scoring one batch of bit logits against the codebook produced.

    ``confidence`` is ``sigmoid(bit_margin) * sigmoid(tag_logit)``, so the two
    squashed factors come back beside it: a consumer that only sees the
    product cannot tell an unreadable tag from a crop that holds no tag, and
    both inputs saturate in float32 long before the model stops separating
    them.
    """

    tag_id: Any
    confidence: Any
    tag_prob: Any
    bit_margin: Any
    tag_logit: Any


def decode_bits(logits: Any, bits: Any) -> BitDecode:
    """Score bit logits against a codebook.

    The confidence is the posterior between the best codeword and the
    runner-up -- the learned analogue of the decoder's Hamming margin.  A
    softmax over all codewords saturates at 1.0 here, because with 36 bits
    and a minimum separation of 10 the winner beats the field by a wide
    margin even when it is wrong; the top-two margin is what actually varies
    with how readable the tag was.
    """
    import torch

    tag_logit = logits[:, -1]
    bit_logits = logits[:, :-1]
    logp = torch.nn.functional.logsigmoid(bit_logits)
    log1p = torch.nn.functional.logsigmoid(-bit_logits)
    scores = logp @ bits.T + log1p @ (1.0 - bits).T
    top2 = scores.topk(2, dim=1)
    pred = top2.indices[:, 0]
    # Scale by the code length before squashing.  Raw margins run to ~150
    # nats, so a bare sigmoid pins nearly everything at 1.0 and the ranking
    # that coverage-at-precision depends on collapses into ties: measured on
    # one model, 2267 distinct values became 619, and coverage read 0.002
    # instead of 0.528.
    margin = (top2.values[:, 0] - top2.values[:, 1]) / bits.shape[1]
    conf = torch.sigmoid(margin) * torch.sigmoid(tag_logit)
    return BitDecode(pred, conf, torch.sigmoid(tag_logit), margin, tag_logit)
