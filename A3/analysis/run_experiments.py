"""
Runs the experiment grid of the paper. Finished runs (result json exists) are
skipped, so the script can be stopped and restarted safely.

    python run_experiments.py tune        # lambda selection on the ml1m validation split
    python run_experiments.py all         # main comparison, baselines and ablations
Use --parallel 2 to run two jobs at the same time on one GPU.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS = [1, 2, 3]
NOISE = [0.0, 0.1, 0.3, 0.5]
LAMBDAS = [0.01, 0.05, 0.2]
# Fixed training budget: every run trains for max_epochs and the epoch with the best
# validation Recall@20 is tested. (Patience-based stopping was dropped because the
# XSimGCL-type models dip and then recover; see the paper, Section VI.)
CL_SET = ["eval_every=2", "patience=1000", "max_epochs=120"]     # ml1m
LARGE_SET = ["eval_every=5", "patience=1000", "max_epochs=100"]  # gowalla / yelp2018
LG_SET = ["eval_every=5", "patience=10", "max_epochs=400"]       # LightGCN on ml1m


def best_lambda(model):
    """
    Lambda with the highest validation Recall@20 in the tuning runs. Tuning was
    done on the main sample (ml1m) only; the chosen value is transferred to the
    other datasets unchanged.
    """
    best, best_lam = -1, None
    for lam in LAMBDAS:
        f = os.path.join(ROOT, "results", "ml1m", f"tune_{model}_lam{lam}.json")
        if os.path.exists(f):
            v = json.load(open(f))["best_val_recall20"]
            if v > best:
                best, best_lam = v, lam
    if best_lam is None:
        raise RuntimeError(f"run tuning first for {model}")
    return best_lam


def job(dataset, model, noise, seed, tag, extra):
    return dict(dataset=dataset, model=model, noise=noise, seed=seed, tag=tag, extra=extra)


def tag_of(model, noise, seed, suffix=""):
    return f"{model}{suffix}_n{int(round(noise * 100))}_s{seed}"


def tune_jobs():
    return [job("ml1m", m, 0.0, 1, f"tune_{m}_lam{lam}", CL_SET + [f"lam={lam}"])
            for m in ["asgcl", "nrgcl"] for lam in LAMBDAS]


def main_jobs(d):
    lam_b, lam_p = best_lambda("asgcl"), best_lambda("nrgcl")
    small = d == "ml1m"
    cl = CL_SET if small else LARGE_SET
    noises = NOISE if small else [0.0, 0.3]
    jobs = []
    for n in noises:
        for s in SEEDS:
            jobs.append(job(d, "asgcl", n, s, tag_of("asgcl", n, s), cl + [f"lam={lam_b}"]))
            jobs.append(job(d, "nrgcl", n, s, tag_of("nrgcl", n, s), cl + [f"lam={lam_p}"]))
    if small:
        for n in NOISE:  # LightGCN 10% and 50% were added later (run_lightgcn_noise.sh)
            for s in SEEDS:
                jobs.append(job(d, "lightgcn", n, s, tag_of("lightgcn", n, s), LG_SET))
        for m in ["simgcl", "sgl", "lightgcl"]:
            # LightGCL collapsed with lambda=0.2 (validation Recall@20 < 0.01), so it uses
            # the smallest value of the grid; see also run_lightgcl_fix.sh
            lam = 0.01 if m == "lightgcl" else lam_b
            for s in SEEDS:
                jobs.append(job(d, m, 0.0, s, tag_of(m, 0.0, s), CL_SET + [f"lam={lam}"]))
    else:
        jobs.append(job(d, "lightgcn", 0.0, 1, tag_of("lightgcn", 0.0, 1),
                        ["eval_every=10", "patience=5", "max_epochs=300"]))
    return jobs


def ablation_jobs(d):
    lam_p = best_lambda("nrgcl")
    small = d == "ml1m"
    cl = CL_SET if small else LARGE_SET
    noises = [0.0, 0.3] if small else [0.3]
    seeds = SEEDS if small else [1, 2]
    # nested ablation (C1 or C2 removed) and alternative specifications
    variants = ["nrgcl_nodeg", "nrgcl_noprune"] + (["nrgcl_trunc", "nrgcl_af"] if small else [])
    jobs = []
    for m in variants:
        for n in noises:
            for s in seeds:
                # the augmentation-free view collapsed with lambda=0.2 (as LightGCL did),
                # so it uses the smallest value of the grid; see run_af_fix.sh
                lam = 0.01 if m == "nrgcl_af" else lam_p
                jobs.append(job(d, m, n, s, tag_of(m, n, s), cl + [f"lam={lam}"]))
    if small:
        for n in noises:
            for s in SEEDS:
                jobs.append(job(d, "nrgcl", n, s, tag_of("nrgcl", n, s, "_p20"),
                                cl + [f"lam={lam_p}", "prune_max=0.2"]))
    return jobs


def run(j):
    out = os.path.join(ROOT, "results", j["dataset"], j["tag"] + ".json")
    if os.path.exists(out):
        return j["tag"], "skip"
    cmd = [sys.executable, os.path.join(ROOT, "src", "train.py"), "--dataset", j["dataset"],
           "--model", j["model"], "--noise", str(j["noise"]), "--seed", str(j["seed"]),
           "--tag", j["tag"], "--set"] + j["extra"]
    log_dir = os.path.join(ROOT, "results", "logs")
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, f"{j['dataset']}_{j['tag']}.log"), "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    print(j["dataset"], j["tag"], "done" if r.returncode == 0 else f"FAILED ({r.returncode})", flush=True)
    return j["tag"], r.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "all", "extra"])
    ap.add_argument("--parallel", type=int, default=2)
    a = ap.parse_args()
    if a.stage == "tune":
        jobs = tune_jobs()
    elif a.stage == "all":
        # priority order: main sample, second sample, then the ablations
        jobs = main_jobs("ml1m") + main_jobs("gowalla") + ablation_jobs("ml1m") + ablation_jobs("gowalla")
    else:
        lam_b, lam_p = best_lambda("asgcl"), best_lambda("nrgcl")
        jobs = [job("yelp2018", m, n, 1, tag_of(m, n, 1), LARGE_SET + [f"lam={l}"])
                for n in [0.0, 0.3] for m, l in [("asgcl", lam_b), ("nrgcl", lam_p)]]
    print(len(jobs), "jobs", flush=True)
    with ThreadPoolExecutor(a.parallel) as ex:
        list(ex.map(run, jobs))
