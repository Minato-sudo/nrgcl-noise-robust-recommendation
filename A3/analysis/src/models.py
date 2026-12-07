"""
Graph collaborative filtering models used in this study.

  LightGCN  : non-contrastive backbone (He et al., 2020)
  SGL       : structural augmentation, edge dropout views (Wu et al., 2021)
  SimGCL    : embedding-noise augmentation, two noisy views (Yu et al., 2022)
  LightGCL  : SVD global view vs. local view (Cai et al., 2023)
  AsGCL     : base paper (Li and Yang, Applied Sciences 2025):
              node attention gate on the ego embeddings + cross-layer contrast
              with uniform noise added between convolution layers
  NRGCL     : our extended model (Noise-Robust GCL), AsGCL plus
              C1 degree-aware gate with O(d) parameters instead of O(N h)
              C2 similarity-guided pruning of edges from the propagation graph
              (truncated BPR and an augmentation-free contrast are kept as
              alternative specifications)
              Each component can be switched off for the nested ablation.

All models share the same embedding size, number of layers, BPR loss,
L2 regularisation and InfoNCE implementation, so differences come only from the
component that defines each model.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def to_torch_sparse(coo, device, csr=True):
    idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    val = torch.tensor(coo.data, dtype=torch.float32)
    t = torch.sparse_coo_tensor(idx, val, coo.shape).coalesce().to(device)
    return t.to_sparse_csr() if csr else t


class SymSpmm(torch.autograd.Function):
    """
    A @ x for a symmetric sparse A. The gradient w.r.t. x is A^T g = A g, so the
    backward pass reuses the same CSR matrix. This is about 8x faster than the
    default torch.sparse.mm backward on our GPU.
    """

    @staticmethod
    def forward(ctx, A, x):
        ctx.A = A
        return A @ x

    @staticmethod
    def backward(ctx, g):
        return None, ctx.A @ g


def info_nce(a, b, tau):
    """InfoNCE over a batch: row k of a and row k of b are positives, the rest negatives."""
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    logits = a @ b.t() / tau
    labels = torch.arange(a.size(0), device=a.device)
    return F.cross_entropy(logits, labels)


def bpr_per_sample(u, p, n):
    return F.softplus(-( (u * p).sum(1) - (u * n).sum(1) ))


class BaseGCF(nn.Module):
    def __init__(self, n_users, n_items, adj, cfg):
        super().__init__()
        self.nu, self.ni = n_users, n_items
        self.adj = adj
        self.cfg = cfg
        self.L = cfg["layers"]
        self.emb = nn.Embedding(n_users + n_items, cfg["dim"])
        if cfg.get("init", "xavier") == "normal":
            nn.init.normal_(self.emb.weight, std=0.1)   # LightGCN official init
        else:
            nn.init.xavier_uniform_(self.emb.weight)

    # ----- propagation helpers -------------------------------------------
    def ego(self):
        return self.emb.weight

    def propagate(self, e0, adj=None, noise_eps=0.0):
        """LightGCN propagation. Returns the list [E0, E1, ..., EL]."""
        adj = self.adj if adj is None else adj
        layers = [e0]
        e = e0
        for _ in range(self.L):
            e = SymSpmm.apply(adj, e)
            if noise_eps > 0:
                # SimGCL style noise: same sign as e, random direction, length eps
                noise = torch.sign(e) * F.normalize(torch.rand_like(e), dim=1) * noise_eps
                if self.cfg.get("noise_mode", "abs") == "rel":
                    # norm-scaled noise: length eps * ||e_v|| for every node and layer
                    noise = noise * e.norm(dim=1, keepdim=True).detach()
                e = e + noise
            layers.append(e)
        return layers

    def split(self, e):
        return e[: self.nu], e[self.nu:]

    def final_embeddings(self):
        """Embeddings used for ranking at evaluation time."""
        layers = self.propagate(self.ego())
        return self.split(torch.stack(layers, 0).mean(0))

    # ----- training loss ----------------------------------------------------
    def rec_loss(self, ue, pe, ne, u0, p0, n0, epoch):
        per = bpr_per_sample(ue, pe, ne)
        loss = per.mean()
        reg = (u0.norm(2).pow(2) + p0.norm(2).pow(2) + n0.norm(2).pow(2)) / (2 * len(ue))
        return loss + self.cfg["reg"] * reg

    def loss(self, users, pos, neg, epoch):
        e0 = self.ego()
        layers = self.propagate(e0)
        u_all, i_all = self.split(torch.stack(layers, 0).mean(0))
        u0, i0 = self.split(e0)
        return self.rec_loss(u_all[users], i_all[pos], i_all[neg],
                             u0[users], i0[pos], i0[neg], epoch), {}

    def cl_on_batch(self, a, b, users, pos):
        """Contrast users and items in the batch (unique ids), as in SGL/SimGCL."""
        tau = self.cfg["tau"]
        uu = torch.unique(users)
        ii = torch.unique(pos)
        au, ai = self.split(a)
        bu, bi = self.split(b)
        return info_nce(au[uu], bu[uu], tau) + info_nce(ai[ii], bi[ii], tau)


class LightGCN(BaseGCF):
    pass


class SGL(BaseGCF):
    """SGL-ED: two edge-dropout subgraphs per epoch, InfoNCE between them."""

    def __init__(self, n_users, n_items, adj, cfg, train_pairs=None, device="cpu"):
        super().__init__(n_users, n_items, adj, cfg)
        self.train_pairs = train_pairs
        self.device = device
        self.views = None

    def new_epoch(self, rng, epoch=1):
        from data import norm_adj
        views = []
        for _ in range(2):
            keep = rng.random(len(self.train_pairs)) >= self.cfg["edge_drop"]
            coo, _ = norm_adj(self.train_pairs[keep], self.nu, self.ni)
            views.append(to_torch_sparse(coo, self.device))
        self.views = views

    def loss(self, users, pos, neg, epoch):
        e0 = self.ego()
        layers = self.propagate(e0)
        u_all, i_all = self.split(torch.stack(layers, 0).mean(0))
        u0, i0 = self.split(e0)
        rec = self.rec_loss(u_all[users], i_all[pos], i_all[neg], u0[users], i0[pos], i0[neg], epoch)
        v1 = torch.stack(self.propagate(e0, self.views[0]), 0).mean(0)
        v2 = torch.stack(self.propagate(e0, self.views[1]), 0).mean(0)
        cl = self.cl_on_batch(v1, v2, users, pos)
        return rec + self.cfg["lam"] * cl, {"cl": cl.item()}


class SimGCL(BaseGCF):
    """Two noisy forward passes are contrasted; ranking uses the clean pass."""

    def final_embeddings(self):
        layers = self.propagate(self.ego())
        return self.split(torch.stack(layers[1:], 0).mean(0))

    def loss(self, users, pos, neg, epoch):
        e0 = self.ego()
        eps = self.cfg["eps"]
        clean = torch.stack(self.propagate(e0)[1:], 0).mean(0)
        u_all, i_all = self.split(clean)
        u0, i0 = self.split(e0)
        rec = self.rec_loss(u_all[users], i_all[pos], i_all[neg], u0[users], i0[pos], i0[neg], epoch)
        v1 = torch.stack(self.propagate(e0, noise_eps=eps)[1:], 0).mean(0)
        v2 = torch.stack(self.propagate(e0, noise_eps=eps)[1:], 0).mean(0)
        cl = self.cl_on_batch(v1, v2, users, pos)
        return rec + self.cfg["lam"] * cl, {"cl": cl.item()}


class LightGCL(BaseGCF):
    """Local LightGCN view vs. a global view rebuilt from a rank-q SVD of the adjacency."""

    def __init__(self, n_users, n_items, adj, cfg, rnorm=None):
        super().__init__(n_users, n_items, adj, cfg)
        # rnorm: normalised user-item block (torch sparse, nu x ni)
        U, S, V = torch.svd_lowrank(rnorm, q=cfg["svd_q"], niter=4)
        self.register_buffer("us", U * S)   # nu x q
        self.register_buffer("vs", V * S)   # ni x q
        self.register_buffer("ut", U.t().contiguous())
        self.register_buffer("vt", V.t().contiguous())

    def global_view(self, e0):
        eu, ei = self.split(e0)
        gu, gi = [eu], [ei]
        cu, ci = eu, ei
        for _ in range(self.L):
            nu_ = self.us @ (self.vt @ ci)
            ni_ = self.vs @ (self.ut @ cu)
            cu, ci = nu_, ni_
            gu.append(cu)
            gi.append(ci)
        return torch.cat([torch.stack(gu, 0).mean(0), torch.stack(gi, 0).mean(0)], 0)

    def loss(self, users, pos, neg, epoch):
        e0 = self.ego()
        local = torch.stack(self.propagate(e0), 0).mean(0)
        u_all, i_all = self.split(local)
        u0, i0 = self.split(e0)
        rec = self.rec_loss(u_all[users], i_all[pos], i_all[neg], u0[users], i0[pos], i0[neg], epoch)
        glob = self.global_view(e0)
        cl = self.cl_on_batch(local, glob, users, pos)
        return rec + self.cfg["lam"] * cl, {"cl": cl.item()}


class NodeGate(nn.Module):
    """
    AsGCL attention (ATT) module as described in the base paper:
    E [N, D] -> global average pooling over D -> att1 [N]
    s = sigmoid(W2 relu(W1 att1)),  output = s (*) E   (one weight per node)
    W1 is N x h and W2 is h x N, so the gate has O(N h) parameters.
    """

    def __init__(self, n_nodes, hidden):
        super().__init__()
        self.fc1 = nn.Linear(n_nodes, hidden)
        self.fc2 = nn.Linear(hidden, n_nodes)

    def forward(self, e):
        att1 = e.mean(1)                      # [N]
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(att1))))  # [N]
        return e * s.unsqueeze(1)


class DegreeGate(nn.Module):
    """
    C1 of NRGCL: per-node weight from the node's own embedding and log-degree.
    s_v = sigmoid(w^T e_v + a * log(1 + deg_v) + b), only D + 2 parameters.
    Initialised so that s is close to 1 (the gate starts as an identity).
    """

    def __init__(self, dim, log_deg):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim))
        self.a = nn.Parameter(torch.zeros(1))
        self.b = nn.Parameter(torch.full((1,), 3.0))
        self.register_buffer("log_deg", log_deg)

    def forward(self, e):
        z = e @ self.w + self.a * (self.log_deg - self.log_deg.mean()) + self.b
        return e * torch.sigmoid(z).unsqueeze(1)


class AsGCL(BaseGCF):
    """
    Base paper. Gate on the ego embeddings, then one propagation pass with uniform
    noise added between layers; the final layer-mean embedding is contrasted with
    the layer-1 embedding (cross-layer contrast, one channel).
    """

    def __init__(self, n_users, n_items, adj, cfg):
        super().__init__(n_users, n_items, adj, cfg)
        self.gate = NodeGate(n_users + n_items, cfg["gate_hidden"])

    def ego(self):
        return self.gate(self.emb.weight)

    def final_embeddings(self):
        layers = self.propagate(self.ego())
        return self.split(torch.stack(layers[1:], 0).mean(0))

    def loss(self, users, pos, neg, epoch):
        e0 = self.ego()
        layers = self.propagate(e0, noise_eps=self.cfg["eps"])
        final = torch.stack(layers[1:], 0).mean(0)
        u_all, i_all = self.split(final)
        raw_u, raw_i = self.split(self.emb.weight)
        rec = self.rec_loss(u_all[users], i_all[pos], i_all[neg],
                            raw_u[users], raw_i[pos], raw_i[neg], epoch)
        cl = self.cl_on_batch(final, layers[self.cfg["cl_layer"]], users, pos)
        return rec + self.cfg["lam"] * cl, {"cl": cl.item()}


class NRGCL(BaseGCF):
    """
    Extended model: Noise-Robust Graph Contrastive Learning (NRGCL).
    It keeps the AsGCL cross-layer contrast and adds two components, each of
    which can be switched off for the nested ablation:
      C1 gate      : 'degree' = degree-aware gate with D + 2 parameters (ours),
                     'node'   = AsGCL gate with O(N h) parameters, 'none' = no gate.
      C2 prune_max : similarity-guided edge pruning. At the start of every epoch
                     the training edges with the lowest user-item cosine similarity
                     (rate growing to prune_max) are removed from the propagation
                     graph only; they stay in the BPR training pairs.
    Alternative specifications (not part of the final NRGCL):
      use_trunc = True : truncated BPR, the rho fraction of positives with the
                         largest loss in each batch is ignored (Wang et al., 2021).
      use_af    = True : augmentation-free ego vs. 1-hop contrast instead of noise.
    """

    def __init__(self, n_users, n_items, adj, cfg, log_deg=None, train_pairs=None, device="cpu"):
        super().__init__(n_users, n_items, adj, cfg)
        g = cfg.get("gate", "degree")
        if g == "degree":
            self.gate = DegreeGate(cfg["dim"], log_deg)
        elif g == "node":
            self.gate = NodeGate(n_users + n_items, cfg["gate_hidden"])
        else:
            self.gate = None
        self.full_adj = adj
        self.train_pairs = train_pairs
        self.device = device
        self.pruned_frac = 0.0

    def ego(self):
        e = self.emb.weight
        return self.gate(e) if self.gate is not None else e

    def final_embeddings(self):
        layers = self.propagate(self.ego())
        if self.cfg.get("use_af", False):
            return self.split(torch.stack(layers, 0).mean(0))
        return self.split(torch.stack(layers[1:], 0).mean(0))

    def ramp(self, epoch, top):
        """Linear ramp from 0 to top over warm_epochs, starting after start_epoch."""
        e = epoch - self.cfg.get("start_epoch", 0)
        return top * min(1.0, max(0.0, e) / max(1, self.cfg["warm_epochs"]))

    @torch.no_grad()
    def new_epoch(self, rng, epoch=1):
        """C2: rebuild the propagation graph without the least similar edges."""
        rate = self.ramp(epoch - 1, self.cfg.get("prune_max", 0.0))
        if rate <= 0:
            self.adj = self.full_adj
            return
        from data import norm_adj
        ue, ie = self.final_embeddings()
        u = torch.as_tensor(self.train_pairs[:, 0], device=self.device)
        i = torch.as_tensor(self.train_pairs[:, 1], device=self.device)
        sim = F.cosine_similarity(ue[u], ie[i], dim=1)
        k = int(rate * len(sim))
        cut = torch.kthvalue(sim, k).values if k > 0 else sim.min() - 1
        keep = (sim > cut).cpu().numpy()
        coo, _ = norm_adj(self.train_pairs[keep], self.nu, self.ni)
        self.adj = to_torch_sparse(coo, self.device)
        self.pruned_frac = 1 - keep.mean()

    def rec_loss(self, ue, pe, ne, u0, p0, n0, epoch):
        per = bpr_per_sample(ue, pe, ne)
        rho = self.ramp(epoch, self.cfg["rho_max"]) if self.cfg.get("use_trunc", True) else 0.0
        if rho > 0:
            keep = int(math.ceil(len(per) * (1 - rho)))
            per, _ = torch.topk(per, keep, largest=False)  # keep the easiest (1 - rho)
        reg = (u0.norm(2).pow(2) + p0.norm(2).pow(2) + n0.norm(2).pow(2)) / (2 * len(ue))
        return per.mean() + self.cfg["reg"] * reg

    def loss(self, users, pos, neg, epoch):
        e0 = self.ego()
        raw_u, raw_i = self.split(self.emb.weight)
        if self.cfg.get("use_af", False):
            layers = self.propagate(e0)
            final = torch.stack(layers, 0).mean(0)
            a, b = layers[0], layers[1]          # ego view vs. natural 1-hop view
        else:
            layers = self.propagate(e0, noise_eps=self.cfg["eps"])
            final = torch.stack(layers[1:], 0).mean(0)
            a, b = final, layers[self.cfg["cl_layer"]]
        u_all, i_all = self.split(final)
        rec = self.rec_loss(u_all[users], i_all[pos], i_all[neg],
                            raw_u[users], raw_i[pos], raw_i[neg], epoch)
        cl = self.cl_on_batch(a, b, users, pos)
        return rec + self.cfg["lam"] * cl, {"cl": cl.item()}
