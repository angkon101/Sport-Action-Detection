"""CMAT-HOI: Cross-Modal Attention Transformer for Human-Object Interaction.

Architecture (unchanged from the thesis; every component can be switched off
for ablation):

    stream_m [B,T,D_m] --ModalityStem--> H_m [B,T,256]                (m in V,P,O,H)
    (H_P, H_O) --BiDirectionalCrossAttention--> (P_enh, O_enh)
    {H_V, P_enh, O_enh, H_H} --GMFU (frame-wise softmax gates)--> F [B,T,256]
    [CLS; F + PE] --3x Pre-LN TransformerEncoder (8 heads, d_ff 1024)--> Z
    [z_CLS; z_attn; z_avg; z_max] (1024) --MLP 1024-512-256-C--> logits

New in v2 (optional, chosen on the validation set):
    modality_dropout  during training each stream is independently replaced,
                      with probability p, by a learned "missing" token sequence
                      (at least one stream is always kept). The same tokens are
                      used at inference when a detector finds nothing, so the
                      model is trained for the missing-modality case it meets
                      at test time.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

DIMS = {"visual": 2048, "pose": 85, "object": 7, "hoi": 16}
ORDER = ("visual", "pose", "object", "hoi")


class TemporalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class ModalityStem(nn.Module):
    """Linear -> LayerNorm -> residual Conv1D(k=3) -> GELU -> Dropout."""

    def __init__(self, in_dim: int, d: int = 256, dropout: float = 0.2):
        super().__init__()
        self.fc, self.norm = nn.Linear(in_dim, d), nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, kernel_size=3, padding=1)
        self.act, self.drop = nn.GELU(), nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(self.fc(x))
        return self.drop(self.act(h + self.conv(h.transpose(1, 2)).transpose(1, 2)))


class BiDirectionalCrossAttention(nn.Module):
    def __init__(self, d: int = 256, heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.p2o = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.o2p = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm_p, self.norm_o, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(dropout)

    def forward(self, p, o):
        pa, _ = self.p2o(p, o, o)
        oa, _ = self.o2p(o, p, p)
        return self.norm_p(p + self.drop(pa)), self.norm_o(o + self.drop(oa))


class GatedMultimodalFusion(nn.Module):
    """GMFU: frame-wise softmax gates over M modality token sequences."""

    def __init__(self, m: int, d: int = 256, dropout: float = 0.2):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(d * m, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, m))
        self.norm = nn.LayerNorm(d)

    def forward(self, toks):
        g = F.softmax(self.gate(torch.cat(toks, -1)), -1)                       # [B,T,M]
        fused = (torch.stack(toks, 2) * g.unsqueeze(-1)).sum(2)
        return self.norm(fused), g


class CMATHOI(nn.Module):
    def __init__(
        self,
        num_classes: int = 82,
        streams: Sequence[str] = ORDER,
        d_model: int = 256,
        heads: int = 8,
        layers: int = 3,
        d_ff: int = 1024,
        dropout: float = 0.2,
        cross_attention: bool = True,
        fusion: str = "gmfu",            # gmfu | concat | mean
        temporal: str = "transformer",   # transformer | none
        pooling: str = "multi",          # multi (CLS+attn+avg+max) | cls | avg
        modality_dropout: float = 0.0,
    ):
        super().__init__()
        self.streams = [s for s in ORDER if s in streams]
        assert self.streams, "need at least one stream"
        self.fusion_kind, self.temporal_kind, self.pooling = fusion, temporal, pooling
        self.modality_dropout = modality_dropout

        self.stems = nn.ModuleDict({s: ModalityStem(DIMS[s], d_model, dropout) for s in self.streams})
        self.missing = nn.ParameterDict({s: nn.Parameter(torch.zeros(1, 1, d_model)) for s in self.streams})
        self.use_xattn = cross_attention and "pose" in self.streams and "object" in self.streams
        if self.use_xattn:
            self.xattn = BiDirectionalCrossAttention(d_model, 4, dropout)

        m = len(self.streams)
        if fusion == "gmfu":
            self.fuse = GatedMultimodalFusion(m, d_model, dropout)
        elif fusion == "concat":
            self.fuse = nn.Sequential(nn.Linear(d_model * m, d_model), nn.LayerNorm(d_model))
        elif fusion != "mean":
            raise ValueError(fusion)

        self.pos = TemporalPositionalEncoding(d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        if temporal == "transformer":
            layer = nn.TransformerEncoderLayer(d_model, heads, d_ff, dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.final_norm = nn.LayerNorm(d_model)
        self.attn_pool = nn.Sequential(nn.Linear(d_model, 128), nn.Tanh(), nn.Linear(128, 1, bias=False))

        pooled = {"multi": 4, "cls": 1, "avg": 1}[pooling] * d_model
        self.head = nn.Sequential(
            nn.Linear(pooled, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(dropout + 0.1),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, num_classes))
        self._init()

    def _init(self):
        for n, p in self.named_parameters():
            if p.dim() > 1 and not n.startswith(("cls", "missing")):
                nn.init.xavier_uniform_(p)

    def _drop_modalities(self, toks: Dict[str, torch.Tensor], present: Optional[Dict[str, torch.Tensor]]):
        """Replace absent / dropped streams by the learned missing token (per sample)."""
        B, T, _ = next(iter(toks.values())).shape
        dev = next(iter(toks.values())).device
        keep = {}
        for s in self.streams:
            k = torch.ones(B, dtype=torch.bool, device=dev) if present is None else present[s].to(dev)
            if self.training and self.modality_dropout > 0:
                k = k & (torch.rand(B, device=dev) >= self.modality_dropout)
            keep[s] = k
        if self.training and self.modality_dropout > 0:            # never drop every stream
            none = ~torch.stack(list(keep.values()), 0).any(0)
            if none.any():
                keep[self.streams[0]] = keep[self.streams[0]] | none
        return {s: torch.where(keep[s].view(B, 1, 1), toks[s], self.missing[s].expand(B, T, -1)) for s in toks}

    def forward(self, x: Dict[str, torch.Tensor], present: Optional[Dict[str, torch.Tensor]] = None):
        """x: {stream: [B,T,D]}; present: optional {stream: bool[B]} (False -> treated as missing)."""
        toks = {s: self.stems[s](x[s]) for s in self.streams}
        toks = self._drop_modalities(toks, present)
        if self.use_xattn:
            toks["pose"], toks["object"] = self.xattn(toks["pose"], toks["object"])
        seq = [toks[s] for s in self.streams]

        gates = None
        if self.fusion_kind == "gmfu":
            fused, gates = self.fuse(seq)
        elif self.fusion_kind == "concat":
            fused = self.fuse(torch.cat(seq, -1))
        else:
            fused = torch.stack(seq, 0).mean(0)

        B = fused.size(0)
        z = torch.cat([self.cls.expand(B, -1, -1), self.pos(fused)], 1)
        if self.temporal_kind == "transformer":
            z = self.final_norm(self.encoder(z))
        cls_out, frames = z[:, 0], z[:, 1:]

        alpha = F.softmax(self.attn_pool(frames).squeeze(-1), -1)
        attn = torch.bmm(alpha.unsqueeze(1), frames).squeeze(1)
        if self.pooling == "multi":
            pooled = torch.cat([cls_out, attn, frames.mean(1), frames.max(1).values], -1)
        elif self.pooling == "cls":
            pooled = cls_out
        else:
            pooled = frames.mean(1)
        return {"logits": self.head(pooled), "temporal_attention": alpha, "gates": gates}
