# -*- coding: utf-8 -*-
"""Shared model definitions for every fresh_start experiment.

All experiment scripts import these classes instead of redefining them locally.
"""

import torch
import torch.nn as nn

# ---- from run_e0.py ----
class E0FusionStats(nn.Module):
    def __init__(self):
        super().__init__()
        self.persona_emb = nn.Embedding(5, 32)
        self.pref_proj = nn.Linear(4, 32)
        self.cat_emb = nn.Embedding(5, 16)
        self.orig_proj = nn.Linear(1, 16)
        self.ratio_proj = nn.Linear(1, 16)
        self.text_proj = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.1))
        self.dyn_proj = nn.Sequential(nn.Linear(12, 64), nn.LayerNorm(64), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(304, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                    nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, persona_id, pref, cat_id, orig, ratio, text, dyn, use_p=True, use_d=True):
        vp = torch.cat([self.persona_emb(persona_id), self.pref_proj(pref)], dim=-1)
        if not use_p:
            vp = torch.zeros_like(vp)
        vs = torch.cat([self.cat_emb(cat_id), self.text_proj(text),
                        self.orig_proj(orig), self.ratio_proj(ratio)], dim=-1)
        vd = self.dyn_proj(dyn)
        if not use_d:
            vd = torch.zeros_like(vd)
        z = torch.cat([vp, vs, vd, vp * vd], dim=-1)
        return self.fusion(z).squeeze(-1)


# ---- from run_ablations.py ----
class AblationFusion(nn.Module):
    def __init__(self, use_product=True):
        super().__init__()
        self.use_product = use_product
        self.persona_emb = nn.Embedding(5, 32)
        self.pref_proj = nn.Linear(4, 32)
        self.cat_emb = nn.Embedding(5, 16)
        self.orig_proj = nn.Linear(1, 16)
        self.ratio_proj = nn.Linear(1, 16)
        self.text_proj = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.1))
        self.dyn_proj = nn.Sequential(nn.Linear(12, 64), nn.LayerNorm(64), nn.ReLU())
        dim = 304 if use_product else 240
        self.fusion = nn.Sequential(nn.Linear(dim, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                    nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, persona_id, pref, cat_id, orig, ratio, text, dyn,
                use_text=True, use_static=True):
        vp = torch.cat([self.persona_emb(persona_id), self.pref_proj(pref)], dim=-1)
        vt = self.text_proj(text)
        if not use_text:
            vt = torch.zeros_like(vt)
        vs = torch.cat([self.cat_emb(cat_id), vt, self.orig_proj(orig), self.ratio_proj(ratio)], dim=-1)
        if not use_static:
            vs = torch.zeros_like(vs)
        vd = self.dyn_proj(dyn)
        parts = [vp, vs, vd]
        if self.use_product:
            parts.append(vp * vd)
        return self.fusion(torch.cat(parts, dim=-1)).squeeze(-1)


# ---- from run_dynamic_ablations.py ----
class CompressorModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.persona_emb = nn.Embedding(5, 32)
        self.pref_proj = nn.Linear(4, 32)
        self.cat_emb = nn.Embedding(5, 16)
        self.orig_proj = nn.Linear(1, 16)
        self.ratio_proj = nn.Linear(1, 16)
        self.text_proj = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.1))
        if kind == "gru":
            self.rnn = nn.GRU(6, 64, batch_first=True)
        elif kind == "lstm":
            self.rnn = nn.LSTM(6, 64, batch_first=True)
        elif kind == "attention":
            self.att_proj = nn.Linear(6, 64)
            self.query = nn.Parameter(torch.randn(64))
            self.att_norm = nn.LayerNorm(64)
        elif kind == "cnn":
            self.conv = nn.Conv1d(6, 64, kernel_size=3, padding=1)
            self.cnn_norm = nn.LayerNorm(64)
        elif kind == "transformer":
            self.in_proj = nn.Linear(6, 64)
            self.pos = nn.Parameter(torch.randn(12, 64))
            layer = nn.TransformerEncoderLayer(d_model=64, nhead=2, dim_feedforward=128,
                                                dropout=0.1, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.tf_norm = nn.LayerNorm(64)
        self.fusion = nn.Sequential(nn.Linear(304, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                    nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def compress(self, seq, lens):
        mask = torch.arange(seq.size(1), device=seq.device)[None, :] < lens[:, None]
        if self.kind in ("gru", "lstm"):
            packed = nn.utils.rnn.pack_padded_sequence(seq, lens.cpu().clamp(min=1),
                                                       batch_first=True, enforce_sorted=False)
            out, h = self.rnn(packed)
            return h[-1] if self.kind == "gru" else h[0][-1]
        if self.kind == "attention":
            h = F.relu(self.att_proj(seq))
            sc = (h * self.query).sum(-1) / 8.0
            sc = sc.masked_fill(~mask, -1e9)
            w = torch.softmax(sc, dim=1).unsqueeze(-1)
            return self.att_norm((h * w).sum(1))
        if self.kind == "cnn":
            h = F.relu(self.conv(seq.transpose(1, 2))).transpose(1, 2)
            h = h.masked_fill(~mask.unsqueeze(-1), -1e9)
            return self.cnn_norm(h.max(dim=1).values)
        h = F.relu(self.in_proj(seq)) + self.pos[None, :, :]
        h = self.encoder(h, src_key_padding_mask=~mask)
        h = h.masked_fill(~mask.unsqueeze(-1), 0.0)
        return self.tf_norm(h.sum(1) / lens[:, None].clamp(min=1))

    def forward(self, persona_id, pref, cat_id, orig, ratio, text, seq, lens):
        vp = torch.cat([self.persona_emb(persona_id), self.pref_proj(pref)], dim=-1)
        vs = torch.cat([self.cat_emb(cat_id), self.text_proj(text),
                        self.orig_proj(orig), self.ratio_proj(ratio)], dim=-1)
        vd = self.compress(seq, lens)
        return self.fusion(torch.cat([vp, vs, vd, vp * vd], dim=-1)).squeeze(-1)


# ---- from run_hard_modes.py ----
class MLPModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.persona_emb = nn.Embedding(5, 32)
        self.pref_proj = nn.Linear(4, 32)
        self.cat_emb = nn.Embedding(5, 16)
        self.orig_proj = nn.Linear(1, 16)
        self.ratio_proj = nn.Linear(1, 16)
        self.text_proj = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.1))
        self.dyn_proj = nn.Sequential(nn.Linear(12, 64), nn.LayerNorm(64), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(304, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                    nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, persona_id, pref, cat_id, orig, ratio, text, dyn, use_p=True, use_d=True):
        vp = torch.cat([self.persona_emb(persona_id), self.pref_proj(pref)], dim=-1)
        if not use_p: vp = torch.zeros_like(vp)
        vs = torch.cat([self.cat_emb(cat_id), self.text_proj(text),
                        self.orig_proj(orig), self.ratio_proj(ratio)], dim=-1)
        vd = self.dyn_proj(dyn)
        if not use_d: vd = torch.zeros_like(vd)
        return self.fusion(torch.cat([vp, vs, vd, vp * vd], dim=-1)).squeeze(-1)


# ---- from run_hard_modes.py ----
class SeqModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.persona_emb = nn.Embedding(5, 32)
        self.pref_proj = nn.Linear(4, 32)
        self.cat_emb = nn.Embedding(5, 16)
        self.orig_proj = nn.Linear(1, 16)
        self.ratio_proj = nn.Linear(1, 16)
        self.text_proj = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.1))
        self.rnn = nn.GRU(6, 64, batch_first=True)
        self.dyn_head = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(304, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                    nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, persona_id, pref, cat_id, orig, ratio, text, seq, lens):
        vp = torch.cat([self.persona_emb(persona_id), self.pref_proj(pref)], dim=-1)
        vs = torch.cat([self.cat_emb(cat_id), self.text_proj(text),
                        self.orig_proj(orig), self.ratio_proj(ratio)], dim=-1)
        packed = nn.utils.rnn.pack_padded_sequence(seq, lens.cpu().clamp(min=1),
                                                   batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        vd = self.dyn_head(h[-1])
        return self.fusion(torch.cat([vp, vs, vd, vp * vd], dim=-1)).squeeze(-1)


# ---- from run_dynamic_interventions.py ----
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.persona_emb = nn.Embedding(5, 32)
        self.pref_proj = nn.Linear(4, 32)
        self.cat_emb = nn.Embedding(5, 16)
        self.orig_proj = nn.Linear(1, 16)
        self.ratio_proj = nn.Linear(1, 16)
        self.text_proj = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.1))
        self.dyn_proj = nn.Sequential(nn.Linear(12, 64), nn.LayerNorm(64), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(304, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                    nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, pid, pref, cat, orig, ratio, text, dyn):
        vp = torch.cat([self.persona_emb(pid), self.pref_proj(pref)], dim=-1)
        vs = torch.cat([self.cat_emb(cat), self.text_proj(text),
                        self.orig_proj(orig), self.ratio_proj(ratio)], dim=-1)
        vd = self.dyn_proj(dyn)
        return self.fusion(torch.cat([vp, vs, vd, vp * vd], dim=-1)).squeeze(-1)


# ---- from run_architecture_ablations.py ----
class E0Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.persona_emb = nn.Embedding(5, 32); self.pref_proj = nn.Linear(4, 32)
        self.cat_emb = nn.Embedding(5, 16)
        self.orig_proj = nn.Linear(1, 16); self.ratio_proj = nn.Linear(1, 16)
        self.text_proj = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.1))
        self.dyn_proj = nn.Sequential(nn.Linear(12, 64), nn.LayerNorm(64), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(304, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                    nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, pid, pref, cat, dense, text, dyn):
        vp = torch.cat([self.persona_emb(pid), self.pref_proj(pref)], -1)
        vs = torch.cat([self.cat_emb(cat), self.text_proj(text),
                        self.orig_proj(dense[:, 0:1]), self.ratio_proj(dense[:, 2:3])], -1)
        vd = self.dyn_proj(dyn)
        return self.fusion(torch.cat([vp, vs, vd, vp * vd], -1)).squeeze(-1)


# ---- from run_architecture_ablations.py ----
class LRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe = nn.Embedding(5, 8); self.ce = nn.Embedding(5, 8)
        self.lin = nn.Linear(22 + 64 + 12 + 4 + 16, 1)

    def forward(self, pid, pref, cat, dense, text, dyn):
        return self.lin(torch.cat([dense, text, dyn, pref, self.pe(pid), self.ce(cat)], -1)).squeeze(-1)


# ---- from run_architecture_ablations.py ----
class FMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("edges", torch.tensor([0.1, 0.2, 0.3, 0.5, 0.7, 0.9]))
        self.embs = nn.ModuleList([nn.Embedding(n, 16) for n in (5, 5, 7, 7, 7, 7)])
        self.linear = nn.ModuleList([nn.Embedding(n, 1) for n in (5, 5, 7, 7, 7, 7)])
        self.bias = nn.Parameter(torch.zeros(1))

    def fields(self, pid, cat, dense, dyn):
        return [pid, cat,
                torch.bucketize(dense[:, 3], self.edges),
                torch.bucketize(dyn[:, 6], self.edges),
                torch.bucketize(dense[:, 11], self.edges * 5),
                torch.bucketize(dense[:, 2], self.edges * 1e6)]

    def forward(self, pid, pref, cat, dense, text, dyn):
        f = self.fields(pid, cat, dense, dyn)
        v = torch.stack([e(x) for e, x in zip(self.embs, f)], 1)
        lin = sum(l(x).squeeze(-1) for l, x in zip(self.linear, f)) + self.bias
        fm = 0.5 * (v.sum(1).pow(2) - v.pow(2).sum(1)).sum(-1)
        return lin + fm


# ---- from run_architecture_ablations.py ----
class WideDeep(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe = nn.Embedding(5, 16); self.ce = nn.Embedding(5, 16)
        self.wide = nn.Linear(22 + 12 + 4 + 32, 1)
        self.deep = nn.Sequential(nn.Linear(22 + 12 + 64 + 4 + 32, 128), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, pid, pref, cat, dense, text, dyn):
        pc = torch.cat([self.pe(pid), self.ce(cat)], -1)
        w = self.wide(torch.cat([dense, dyn, pref, pc], -1))
        d = self.deep(torch.cat([dense, dyn, text, pref, pc], -1))
        return (w + d).squeeze(-1)


# ---- from run_architecture_ablations.py ----
class DCN(nn.Module):
    def __init__(self, dim=134, layers=2):
        super().__init__()
        self.pe = nn.Embedding(5, 16); self.ce = nn.Embedding(5, 16)
        self.cross = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layers)])
        self.bias = nn.ParameterList([nn.Parameter(torch.zeros(dim)) for _ in range(layers)])
        self.deep = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.out = nn.Linear(dim + 1, 1)

    def forward(self, pid, pref, cat, dense, text, dyn):
        x0 = torch.cat([dense, dyn, text, pref, self.pe(pid), self.ce(cat)], -1)
        x = x0
        for c, b in zip(self.cross, self.bias):
            x = x0 * (c(x) + b) + x
        return self.out(torch.cat([x, self.deep(x0)], -1)).squeeze(-1)


# ---- from run_architecture_ablations.py ----
class DeepFM(FMModel):
    def __init__(self):
        super().__init__()
        self.deep = nn.Sequential(nn.Linear(22 + 12 + 64 + 4 + 32, 128), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, pid, pref, cat, dense, text, dyn):
        fm = super().forward(pid, pref, cat, dense, text, dyn)
        pc = torch.cat([self.embs[0](pid), self.embs[1](cat)], -1)
        d = self.deep(torch.cat([dense, dyn, text, pref, pc], -1)).squeeze(-1)
        return fm + d


# ---- from run_architecture_ablations.py ----
class TransformerCross(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe = nn.Embedding(5, 64)
        self.projs = nn.ModuleList([nn.Linear(64, 64), nn.Linear(1, 64), nn.Linear(1, 64),
                                    nn.Linear(1, 64), nn.Linear(12, 64), nn.Linear(26, 64)])
        layer = nn.TransformerEncoderLayer(64, 4, 128, 0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 1)
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, pid, pref, cat, dense, text, dyn):
        toks = [self.pe(pid), self.projs[0](text), self.projs[1](dense[:, 2:3]),
                self.projs[2](dyn[:, 6:7]), self.projs[3](dense[:, 11:12]),
                self.projs[4](dyn), self.projs[5](torch.cat([dense, pref], -1))]
        h = self.enc(torch.stack(toks, 1)).mean(1)
        return self.head(h).squeeze(-1)


# ---- from run_architecture_ablations.py ----
class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe = nn.Embedding(5, 32); self.pref_proj = nn.Linear(4, 32)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(22 + 12 + 64 + 64, 64), nn.ReLU(),
                                                   nn.Linear(64, 1)) for _ in range(4)])
        self.gate = nn.Linear(64, 4)

    def forward(self, pid, pref, cat, dense, text, dyn):
        p = torch.cat([self.pe(pid), self.pref_proj(pref)], -1)
        x = torch.cat([dense, dyn, text, p], -1)
        w = torch.softmax(self.gate(p), -1)
        out = torch.stack([e(x).squeeze(-1) for e in self.experts], -1)
        return (w * out).sum(-1)


# ---- from run_architecture_ablations.py ----
class FiLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe = nn.Embedding(5, 32); self.pref_proj = nn.Linear(4, 32)
        self.cat_emb = nn.Embedding(5, 16)
        self.orig_proj = nn.Linear(1, 16); self.ratio_proj = nn.Linear(1, 16)
        self.text_proj = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU())
        self.dyn_proj = nn.Sequential(nn.Linear(12, 64), nn.LayerNorm(64), nn.ReLU())
        self.gamma = nn.Linear(64, 64); self.beta = nn.Linear(64, 64)
        self.head = nn.Sequential(nn.Linear(304, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, pid, pref, cat, dense, text, dyn):
        p = torch.cat([self.pe(pid), self.pref_proj(pref)], -1)
        s = torch.cat([self.cat_emb(cat), self.text_proj(text),
                       self.orig_proj(dense[:, 0:1]), self.ratio_proj(dense[:, 2:3])], -1)
        d0 = self.dyn_proj(dyn)
        d = torch.sigmoid(self.gamma(p)) * d0 + self.beta(p)
        return self.head(torch.cat([p, s, d, p * d], -1)).squeeze(-1)


# ---- from run_architecture_ablations.py ----
class Bilinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe = nn.Embedding(5, 32); self.pref_proj = nn.Linear(4, 32)
        self.cat_emb = nn.Embedding(5, 16)
        self.orig_proj = nn.Linear(1, 16); self.ratio_proj = nn.Linear(1, 16)
        self.text_proj = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU())
        self.dyn_proj = nn.Sequential(nn.Linear(12, 64), nn.LayerNorm(64), nn.ReLU())
        self.W = nn.Parameter(torch.randn(64, 64) * 0.02)
        self.head = nn.Sequential(nn.Linear(304, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, pid, pref, cat, dense, text, dyn):
        p = torch.cat([self.pe(pid), self.pref_proj(pref)], -1)
        s = torch.cat([self.cat_emb(cat), self.text_proj(text),
                       self.orig_proj(dense[:, 0:1]), self.ratio_proj(dense[:, 2:3])], -1)
        d = self.dyn_proj(dyn)
        b = torch.bmm(p.unsqueeze(1), self.W.expand(p.size(0), -1, -1)).squeeze(1) * d
        return self.head(torch.cat([p, s, d, b], -1)).squeeze(-1)


# ---- from run_architecture_ablations.py ----
class TabTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe = nn.Embedding(5, 64); self.ce = nn.Embedding(5, 64)
        self.tok = nn.ModuleList([nn.Linear(6, 64), nn.Linear(6, 64),
                                  nn.Linear(6, 64), nn.Linear(4, 64)])
        self.text_proj = nn.Linear(64, 64); self.dyn_proj = nn.Linear(12, 64)
        layer = nn.TransformerEncoderLayer(64, 4, 128, 0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 1)
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, pid, pref, cat, dense, text, dyn):
        toks = [self.pe(pid), self.ce(cat), self.text_proj(text), self.dyn_proj(dyn)] + \
               [p(dense[:, i*6:(i+1)*6]) for i, p in enumerate(self.tok)]
        return self.head(self.enc(torch.stack(toks, 1)).mean(1)).squeeze(-1)

