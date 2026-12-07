"""
Data loading, splitting and noise injection.

Datasets
  ml1m      : MovieLens-1M, binarised (rating >= 3), our own 80/10/10 per-user split
  gowalla   : LightGCN public split (train/test); 10% of train held out for validation
  yelp2018  : LightGCN public split (train/test); 10% of train held out for validation

Everything is returned as plain numpy arrays of (user, item) pairs so that every
model in this project is trained and evaluated on exactly the same data.
"""
import os
import numpy as np
import scipy.sparse as sp

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROC = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
SPLIT_SEED = 2026  # fixed seed for the train/val/test split (never changed)


def _read_lightgcn_file(path):
    pairs = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            u = int(parts[0])
            for i in parts[1:]:
                pairs.append((u, int(i)))
    return np.array(pairs, dtype=np.int64)


def _per_user_split(pairs, fractions, rng):
    """Split each user's interactions randomly into len(fractions) parts."""
    order = np.argsort(pairs[:, 0], kind="stable")
    pairs = pairs[order]
    users, starts = np.unique(pairs[:, 0], return_index=True)
    ends = np.append(starts[1:], len(pairs))
    parts = [[] for _ in fractions]
    for s, e in zip(starts, ends):
        idx = rng.permutation(np.arange(s, e))
        n = e - s
        cuts = np.floor(np.cumsum(fractions)[:-1] * n).astype(int)
        for k, chunk in enumerate(np.split(idx, cuts)):
            parts[k].append(pairs[chunk])
    return [np.concatenate(p) if len(p) else np.zeros((0, 2), np.int64) for p in parts]


def _build_ml1m(rng):
    # ratings.dat uses '::' as separator, so it is parsed line by line
    rows = []
    with open(os.path.join(RAW, "ml-1m", "ratings.dat")) as f:
        for line in f:
            u, i, rating, _ = line.strip().split("::")
            if int(rating) >= 3:  # implicit feedback: rating 3 or higher counts as positive
                rows.append((int(u), int(i)))
    pairs = np.array(rows, dtype=np.int64)
    # re-index users and items to 0..n-1
    _, pairs[:, 0] = np.unique(pairs[:, 0], return_inverse=True)
    _, pairs[:, 1] = np.unique(pairs[:, 1], return_inverse=True)
    # keep users with at least 10 positives so that every user has val and test items
    cnt = np.bincount(pairs[:, 0])
    keep = cnt[pairs[:, 0]] >= 10
    pairs = pairs[keep]
    _, pairs[:, 0] = np.unique(pairs[:, 0], return_inverse=True)
    _, pairs[:, 1] = np.unique(pairs[:, 1], return_inverse=True)
    train, val, test = _per_user_split(pairs, [0.8, 0.1, 0.1], rng)
    return train, val, test


def _build_lightgcn(name, rng):
    tr = _read_lightgcn_file(os.path.join(RAW, name, "train.txt"))
    te = _read_lightgcn_file(os.path.join(RAW, name, "test.txt"))
    # hold out 10% of each user's training interactions for early stopping
    train, val = _per_user_split(tr, [0.9, 0.1], rng)
    return train, val, te


def load_dataset(name):
    """Return dict with train/val/test pair arrays and sizes (cached on disk)."""
    os.makedirs(PROC, exist_ok=True)
    cache = os.path.join(PROC, f"{name}.npz")
    if not os.path.exists(cache):
        rng = np.random.default_rng(SPLIT_SEED)
        if name == "ml1m":
            train, val, test = _build_ml1m(rng)
        elif name in ("gowalla", "yelp2018"):
            train, val, test = _build_lightgcn(name, rng)
        else:
            raise ValueError(name)
        np.savez_compressed(cache, train=train, val=val, test=test)
    d = np.load(cache)
    train, val, test = d["train"], d["val"], d["test"]
    n_users = int(max(train[:, 0].max(), val[:, 0].max(), test[:, 0].max())) + 1
    n_items = int(max(train[:, 1].max(), val[:, 1].max(), test[:, 1].max())) + 1
    return dict(name=name, train=train, val=val, test=test,
                n_users=n_users, n_items=n_items)


def inject_noise(data, ratio, seed=7):
    """
    Add ratio * |train| fake interactions to the training set only.
    A fake interaction pairs a random user with a random item that the user has
    never interacted with in train, validation or test. The noise seed depends
    only on the ratio, so every model sees exactly the same corrupted graph.
    """
    if ratio <= 0:
        return data
    rng = np.random.default_rng(seed + int(round(ratio * 1000)))
    nu, ni = data["n_users"], data["n_items"]
    seen = set()
    for arr in (data["train"], data["val"], data["test"]):
        seen.update((arr[:, 0] * ni + arr[:, 1]).tolist())
    n_fake = int(round(ratio * len(data["train"])))
    fake = set()
    while len(fake) < n_fake:
        u = rng.integers(0, nu, size=n_fake)
        i = rng.integers(0, ni, size=n_fake)
        for key in (u * ni + i).tolist():
            if key not in seen and key not in fake:
                fake.add(key)
                if len(fake) == n_fake:
                    break
    fake = np.array(sorted(fake), dtype=np.int64)
    fake_pairs = np.stack([fake // ni, fake % ni], axis=1)
    out = dict(data)
    out["train"] = np.concatenate([data["train"], fake_pairs])
    out["n_fake"] = n_fake
    return out


def norm_adj(train, n_users, n_items):
    """Symmetric normalised bipartite adjacency D^-1/2 A D^-1/2 (scipy COO)."""
    n = n_users + n_items
    u, i = train[:, 0], train[:, 1] + n_users
    rows = np.concatenate([u, i])
    cols = np.concatenate([i, u])
    A = sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    deg = np.asarray(A.sum(1)).ravel()
    dinv = np.power(deg, -0.5, where=deg > 0, out=np.zeros_like(deg))
    D = sp.diags(dinv)
    return (D @ A @ D).tocoo(), deg


def stats(data):
    n_int = len(data["train"]) + len(data["val"]) + len(data["test"])
    dens = n_int / (data["n_users"] * data["n_items"])
    return dict(users=data["n_users"], items=data["n_items"], interactions=n_int,
                train=len(data["train"]), val=len(data["val"]), test=len(data["test"]),
                sparsity=1 - dens)
