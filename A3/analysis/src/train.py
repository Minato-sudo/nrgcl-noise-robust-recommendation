"""
Train and evaluate one (dataset, model, noise ratio, seed) configuration.

Example:
    python src/train.py --dataset ml1m --model asgcl --seed 1
    python src/train.py --dataset gowalla --model rafgcl --noise 0.3 --seed 2

Writes results/<dataset>/<tag>.json (summary) and results/<dataset>/<tag>_users.npz
(per-user test Recall@20 and NDCG@20, used for the paired significance tests).
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, os.path.dirname(__file__))
from data import load_dataset, inject_noise, norm_adj, stats  # noqa: E402
import models as M  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")

# Shared hyper-parameters. Values follow the base paper where it reports them
# (d = 64, 3 layers, lr = 0.001, batch 4096, lambda = 0.2) and the original
# papers of each baseline otherwise.
DEFAULTS = dict(dim=64, layers=3, lr=1e-3, batch=4096, reg=1e-4,
                lam=0.2, tau=0.2, eps=0.1, cl_layer=1,
                edge_drop=0.1, svd_q=5, gate_hidden=64,
                rho_max=0.1, warm_epochs=10,
                max_epochs=300, eval_every=5, patience=4)

MODEL_OVERRIDES = {
    "lightgcn": dict(),
    "sgl": dict(lam=0.1),
    "simgcl": dict(),
    "lightgcl": dict(),
    "asgcl": dict(),
    "nrgcl": dict(gate="degree", use_trunc=False, prune_max=0.1),
    # nested ablation: one component of NRGCL removed at a time
    "nrgcl_nodeg": dict(gate="node", use_trunc=False, prune_max=0.1),     # C1 -> AsGCL gate
    "nrgcl_noprune": dict(gate="degree", use_trunc=False, prune_max=0.0), # C2 removed
    # alternative specifications
    "nrgcl_trunc": dict(gate="degree", use_trunc=True, prune_max=0.1),    # + truncated BPR
    "nrgcl_af": dict(gate="degree", use_trunc=False, prune_max=0.1, use_af=True),
}


def parse_value(v):
    """Turn a command-line string into bool / int / float / str."""
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def csr_from_pairs(pairs, nu, ni):
    return sp.csr_matrix((np.ones(len(pairs), dtype=np.float32), (pairs[:, 0], pairs[:, 1])),
                         shape=(nu, ni))


def sample_negatives(users, train_csr, ni, rng):
    """One uniformly sampled negative item per (user, positive) pair."""
    neg = rng.integers(0, ni, size=len(users))
    for _ in range(20):
        bad = np.asarray(train_csr[users, neg]).ravel() > 0
        if not bad.any():
            break
        neg[bad] = rng.integers(0, ni, size=int(bad.sum()))
    return neg


@torch.no_grad()
def evaluate(model, users, gt_csr, excl_csr, item_pop, tail_mask, K=20, batch=2048,
             device="cuda", return_lists=False):
    """
    Full-ranking evaluation over all items (vectorised on the GPU). Training items
    (and, for the test set, validation items) are excluded from the ranking.
    Returns per-user Recall@K / NDCG@K, Recall@10 / NDCG@10, long-tail recall,
    catalogue coverage and the popularity of recommended items.
    """
    model.eval()
    ue, ie = model.final_embeddings()
    disc = 1.0 / torch.log2(torch.arange(2, K + 2, device=device, dtype=torch.float32))
    cdisc = torch.cumsum(disc, 0)
    tail_t = torch.as_tensor(tail_mask, device=device)
    cols = {k: [] for k in ("recall20", "ndcg20", "recall10", "ndcg10", "tail_recall20")}
    rec_items = []
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        scores = ue[torch.as_tensor(ub, device=device)] @ ie.t()
        ex = excl_csr[ub].tocoo()
        scores[torch.as_tensor(ex.row, device=device), torch.as_tensor(ex.col, device=device)] = -1e9
        top = torch.topk(scores, K, dim=1).indices
        rec_items.append(top.cpu().numpy())
        g = gt_csr[ub].tocoo()
        gt = torch.zeros_like(scores, dtype=torch.bool)
        gt[torch.as_tensor(g.row, device=device), torch.as_tensor(g.col, device=device)] = True
        n = gt.sum(1).float()
        hit = gt.gather(1, top).float()
        idx = lambda m: (torch.clamp(m, max=K) - 1).long()
        cols["recall20"].append(hit.sum(1) / n)
        cols["ndcg20"].append((hit * disc).sum(1) / cdisc[idx(n)])
        cols["recall10"].append(hit[:, :10].sum(1) / n)
        cols["ndcg10"].append((hit[:, :10] * disc[:10]).sum(1) / cdisc[idx(torch.clamp(n, max=10))])
        gt_tail = gt & tail_t.unsqueeze(0)
        nt = gt_tail.sum(1).float()
        ht = gt_tail.gather(1, top).float().sum(1)
        cols["tail_recall20"].append(torch.where(nt > 0, ht / nt.clamp(min=1), torch.full_like(nt, float("nan"))))
    out = {k: torch.cat(v).cpu().numpy() for k, v in cols.items()}
    rec_items = np.concatenate(rec_items)
    out.update(coverage20=len(np.unique(rec_items)) / len(item_pop),
               arp20=float(item_pop[rec_items].mean()),
               tail_share20=float(tail_mask[rec_items].mean()))
    model.train()
    if return_lists:
        out["lists"] = rec_items
    return out


def build_model(name, data, adj_t, deg, cfg, device):
    nu, ni = data["n_users"], data["n_items"]
    if name == "lightgcn":
        return M.LightGCN(nu, ni, adj_t, cfg)
    if name == "sgl":
        return M.SGL(nu, ni, adj_t, cfg, train_pairs=data["train"], device=device)
    if name == "simgcl":
        return M.SimGCL(nu, ni, adj_t, cfg)
    if name == "lightgcl":
        # normalised user-item block of the adjacency for the SVD
        coo, _ = norm_adj(data["train"], nu, ni)
        csr = coo.tocsr()[:nu, nu:].tocoo()
        r = M.to_torch_sparse(csr, device, csr=False)
        return M.LightGCL(nu, ni, adj_t, cfg, rnorm=r)
    if name == "asgcl":
        return M.AsGCL(nu, ni, adj_t, cfg)
    if name.startswith("nrgcl"):
        log_deg = torch.tensor(np.log1p(deg), dtype=torch.float32)
        return M.NRGCL(nu, ni, adj_t, cfg, log_deg=log_deg,
                       train_pairs=data["train"], device=device)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml1m")
    ap.add_argument("--model", default="lightgcn")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="override cfg, e.g. lam=0.1")
    ap.add_argument("--max_epochs", type=int, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(DEFAULTS)
    cfg.update(MODEL_OVERRIDES[args.model])
    if args.model == "lightgcn":
        cfg["max_epochs"] = 600  # slower to converge without CL, so a larger budget
    for kv in args.set:
        k, v = kv.split("=")
        cfg[k] = parse_value(v)
    if args.max_epochs:
        cfg["max_epochs"] = args.max_epochs

    tag = args.tag or f"{args.model}_n{int(args.noise * 100)}_s{args.seed}"
    out_dir = os.path.join(ROOT, "results", args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    data = load_dataset(args.dataset)
    clean_train = data["train"]
    data = inject_noise(data, args.noise)
    nu, ni = data["n_users"], data["n_items"]

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    coo, deg = norm_adj(data["train"], nu, ni)
    adj_t = M.to_torch_sparse(coo, device)
    model = build_model(args.model, data, adj_t, deg, cfg, device).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    train_csr = csr_from_pairs(data["train"], nu, ni)
    val_csr = csr_from_pairs(data["val"], nu, ni)
    test_csr = csr_from_pairs(data["test"], nu, ni)
    # popularity and long-tail definition come from the CLEAN training data
    item_pop = np.bincount(clean_train[:, 1], minlength=ni).astype(np.float64)
    order = np.argsort(-item_pop)
    head = np.zeros(ni, dtype=bool)
    head[order[: int(0.2 * ni)]] = True   # top 20% most popular items = head
    tail_mask = ~head
    val_users = np.unique(data["val"][:, 0])
    test_users = np.unique(data["test"][:, 0])
    test_excl = (train_csr + val_csr).tocsr()
    test_excl.data[:] = 1

    torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
    best, best_state, best_epoch, bad = -1, None, 0, 0
    best_adj = model.adj
    epoch_times, curve = [], []
    pairs = data["train"]
    for epoch in range(1, cfg["max_epochs"] + 1):
        t0 = time.time()
        if hasattr(model, "new_epoch"):
            model.new_epoch(rng, epoch)
        perm = rng.permutation(len(pairs))
        users_all = pairs[perm, 0]
        pos_all = pairs[perm, 1]
        neg_all = sample_negatives(users_all, train_csr, ni, rng)
        tot = 0.0
        for s in range(0, len(perm), cfg["batch"]):
            u = torch.as_tensor(users_all[s:s + cfg["batch"]], device=device)
            p = torch.as_tensor(pos_all[s:s + cfg["batch"]], device=device)
            n = torch.as_tensor(neg_all[s:s + cfg["batch"]], device=device)
            loss, _ = model.loss(u, p, n, epoch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        if device == "cuda":
            torch.cuda.synchronize()
        epoch_times.append(time.time() - t0)

        if epoch % cfg["eval_every"] == 0 or epoch == cfg["max_epochs"]:
            v = evaluate(model, val_users, val_csr, train_csr, item_pop, tail_mask, device=device)
            vr = float(v["recall20"].mean())
            curve.append((epoch, tot / max(1, len(perm) // cfg["batch"]), vr))
            print(f"[{tag}] ep {epoch:3d} loss {tot:.2f} val R@20 {vr:.4f} "
                  f"({np.mean(epoch_times):.2f}s/ep)", flush=True)
            if vr > best:
                best, best_epoch, bad = vr, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
                best_adj = model.adj  # NRGCL changes its propagation graph each epoch
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break

    model.load_state_dict(best_state)
    model.adj = best_adj
    t = evaluate(model, test_users, test_csr, test_excl, item_pop, tail_mask, device=device)
    peak_mem = torch.cuda.max_memory_allocated() / 2 ** 20 if device == "cuda" else 0.0

    # user activity groups (tertiles of clean training degree) for the sparsity analysis
    udeg = np.bincount(clean_train[:, 0], minlength=nu)[test_users]
    q1, q2 = np.quantile(udeg, [1 / 3, 2 / 3])
    grp = np.where(udeg <= q1, 0, np.where(udeg <= q2, 1, 2))
    summary = dict(
        dataset=args.dataset, model=args.model, noise=args.noise, seed=args.seed, tag=tag,
        cfg=cfg, stats=stats(data), n_params=int(n_params),
        best_epoch=best_epoch, epochs_run=len(epoch_times), best_val_recall20=best,
        sec_per_epoch=float(np.mean(epoch_times)), train_time_sec=float(np.sum(epoch_times)),
        peak_mem_mb=peak_mem,
        recall20=float(t["recall20"].mean()), ndcg20=float(t["ndcg20"].mean()),
        recall10=float(t["recall10"].mean()), ndcg10=float(t["ndcg10"].mean()),
        tail_recall20=float(np.nanmean(t["tail_recall20"])),
        coverage20=t["coverage20"], arp20=t["arp20"], tail_share20=t["tail_share20"],
        recall20_by_group=[float(t["recall20"][grp == g].mean()) for g in range(3)],
        ndcg20_by_group=[float(t["ndcg20"][grp == g].mean()) for g in range(3)],
        group_cuts=[float(q1), float(q2)],
        curve=curve,
    )
    with open(os.path.join(out_dir, tag + ".json"), "w") as f:
        json.dump(summary, f, indent=1)
    np.savez_compressed(os.path.join(out_dir, tag + "_users.npz"), users=test_users,
                        recall20=t["recall20"], ndcg20=t["ndcg20"], group=grp)
    print(f"[{tag}] TEST R@20 {summary['recall20']:.4f} N@20 {summary['ndcg20']:.4f} "
          f"best_ep {best_epoch} time {summary['train_time_sec']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
