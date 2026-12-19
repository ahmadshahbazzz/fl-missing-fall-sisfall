"""Missing-class FL on SisFall: does the bias and the SC-FedAvg fix survive
(1) free-living fall prevalence (pi* down to 0.01) and (2) elderly clients
that naturally have no falls?

Follows Sec. 4.4 of Shao et al., "Objective Mismatch in Federated Learning
under Missing Class Support", IEICE Trans. Fundamentals E109-A(11), 2026.
Pure numpy. Usage: python mcfl_sisfall.py /path/to/SisFall_dataset
"""
import sys, os, glob, json, csv
import numpy as np

FS, WIN, STRIDE = 200, 400, 200          # 2 s windows, 1 s stride
R, E, ETA, LAM, BS = 300, 5, 0.05, 1e-3, 32
ETA_S = 0.05                             # paper does not give eta_s; assumed = eta
NS = 20
SEEDS = [42, 123, 2024, 7, 31]
OUT = os.path.dirname(os.path.abspath(__file__))


# ---------- data ----------
def feats(x):
    w = np.lib.stride_tricks.sliding_window_view(x, WIN, axis=0)[::STRIDE]  # (n,9,WIN)
    return np.concatenate([w.mean(2), w.std(2), w.min(2), w.max(2),
                           np.sqrt((w ** 2).mean(2)), np.abs(w).mean(2)], 1)  # 54


def load(root, cache=os.path.join(OUT, "sisfall_windows.npz")):
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d["X"], d["y"], d["subj"], d["trial"]
    X, y, subj, trial = [], [], [], []
    for f in sorted(glob.glob(os.path.join(root, "S[AE]*", "*.txt"))):
        name = os.path.basename(f)[:-4]                   # e.g. F05_SA03_R02
        rows = [l.strip().rstrip(";").split(",") for l in open(f) if l.strip()]
        x = np.array([[float(v) for v in r] for r in rows if len(r) == 9])
        if len(x) < WIN:
            continue
        F = feats(x)
        X.append(F); y += [int(name[0] == "F")] * len(F)
        subj += [name.split("_")[1]] * len(F); trial += [name] * len(F)
    X = np.vstack(X); y = np.array(y); subj = np.array(subj); trial = np.array(trial)
    np.savez_compressed(cache, X=X, y=y, subj=subj, trial=trial)
    return X, y, subj, trial


def split_trials(trial_ids, rng, frac=0.8):
    u = np.unique(trial_ids); rng.shuffle(u)
    tr = set(u[: int(round(frac * len(u)))])
    return np.array([t in tr for t in trial_ids])


# ---------- model: binary logistic (== 2-class softmax) ----------
def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def grad(w, X, y, cw=None):
    p = sig(X @ w)
    g = p - y if cw is None else (p - y) * cw[y]
    return X.T @ g / len(y) + LAM * w


def fedavg(clients, Xs_srv, rng, method):
    """clients: list of (X, y). method in fedavg|reweight|sc."""
    d = clients[0][0].shape[1]
    w = np.zeros(d)
    n = np.array([len(c[1]) for c in clients], float); pk = n / n.sum()
    cws = []
    for _, yk in clients:
        cnt = np.bincount(yk, minlength=2).astype(float)
        cw = np.where(cnt > 0, len(yk) / (2 * np.maximum(cnt, 1)), 0.0)
        cws.append(cw if method == "reweight" else None)
    ys_srv = np.ones(len(Xs_srv), int) if Xs_srv is not None else None
    for _ in range(R):
        agg = np.zeros(d)
        for (Xk, yk), cw, p in zip(clients, cws, pk):
            wk = w.copy()
            for _ in range(E):
                b = rng.integers(0, len(yk), min(BS, len(yk)))
                wk -= ETA * grad(wk, Xk[b], yk[b], cw)
            agg += p * wk
        w = agg
        if method == "sc":
            w = w - ETA_S * grad(w, Xs_srv, ys_srv)
    return w


def metrics(w, X, y):
    s = X @ w; p = (s > 0).astype(int)
    tp = ((p == 1) & (y == 1)).sum(); fn = ((p == 0) & (y == 1)).sum()
    fp = ((p == 1) & (y == 0)).sum(); tn = ((p == 0) & (y == 0)).sum()
    rec = tp / max(tp + fn, 1); far = fp / max(fp + tn, 1)
    # average precision (AUCPR), threshold-free
    o = np.argsort(-s); yy = y[o]; ctp = np.cumsum(yy)
    ap = (ctp / np.arange(1, len(yy) + 1))[yy == 1].mean() if yy.sum() else np.nan
    return dict(recall=rec, far=far, acc=(tp + tn) / len(y), aucpr=ap)


def add1(X):
    return np.hstack([X, np.ones((len(X), 1))])


# ---------- experiments ----------
def exp1(X, y, subj, trial):
    """Free-living prevalence sweep on SA01-23 (paper protocol + pi* subsampling)."""
    sa = [f"SA{i:02d}" for i in range(1, 24)]
    srv_pool = np.where((subj == "SE06") & (y == 1))[0]   # held-out subject, not in federation
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        tr_mask = np.zeros(len(y), bool)
        for s in sa:
            idx = np.where(subj == s)[0]
            tr_mask[idx] = split_trials(trial[idx], rng)
        fed = np.isin(subj, sa)
        tr, te = np.where(fed & tr_mask)[0], np.where(fed & ~tr_mask)[0]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8      # stats from federation train data
        Z = add1((X - mu) / sd)
        srv = rng.choice(srv_pool, NS, replace=False)
        for pi in [None, 0.10, 0.03, 0.01]:
            # subsample fall windows in training to reach target prevalence (test untouched)
            keep = np.ones(len(y), bool)
            if pi is not None:
                f_tr = tr[y[tr] == 1]; n0 = (y[tr] == 0).sum()
                nf = int(round(pi * n0 / (1 - pi)))
                drop = rng.choice(f_tr, len(f_tr) - nf, replace=False); keep[drop] = False
            for rho in [0.0, 0.2, 0.4, 0.6, 0.8]:
                miss = set(rng.permutation(sa)[: int(np.ceil(len(sa) * rho))])
                clients = []
                for s in sa:
                    i = tr[(subj[tr] == s) & keep[tr]]
                    if s in miss:
                        i = i[y[i] == 0]
                    clients.append((Z[i], y[i]))
                pi_real = np.concatenate([c[1] for c in clients]).mean()
                for m in ["fedavg", "reweight", "sc"]:
                    w = fedavg(clients, Z[srv], np.random.default_rng(seed), m)
                    r = metrics(w, Z[te], y[te])
                    rows.append(dict(exp=1, seed=seed, pi_target=pi if pi is not None else "native",
                                     pi_train=round(pi_real, 4), rho=rho, method=m, **r))
                print(seed, pi, rho, flush=True)
    return rows


def exp2(X, y, subj, trial):
    """Elderly clients: SE subjects (all fall-free except SE06) join the federation.
    Server rare data from SA23 (held out); test: SA test split, SE ADL test split, SE06 falls."""
    sa = [f"SA{i:02d}" for i in range(1, 23)]
    se = sorted(set(s for s in np.unique(subj) if s.startswith("SE")) - {"SE06"})
    srv_pool = np.where((subj == "SA23") & (y == 1))[0]
    se06_f = np.where((subj == "SE06") & (y == 1))[0]
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        tr_mask = np.zeros(len(y), bool)
        for s in sa + se:
            idx = np.where(subj == s)[0]
            tr_mask[idx] = split_trials(trial[idx], rng)
        srv = rng.choice(srv_pool, NS, replace=False)
        for fed_set, tag in [(sa, "SA only"), (sa + se, "SA + SE")]:
            fed = np.isin(subj, fed_set)
            tr = np.where(fed & tr_mask)[0]
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
            Z = add1((X - mu) / sd)
            clients = [(Z[tr[subj[tr] == s]], y[tr[subj[tr] == s]]) for s in fed_set]
            rho = sum(len(c[1]) for c in clients if c[1].sum() == 0) / len(tr)
            te_sa = np.where(np.isin(subj, sa) & ~tr_mask)[0]
            te_se = np.where(np.isin(subj, se) & ~tr_mask)[0]
            for m in ["fedavg", "reweight", "sc"]:
                w = fedavg(clients, Z[srv], np.random.default_rng(seed), m)
                a = metrics(w, Z[te_sa], y[te_sa])
                b = metrics(w, Z[te_se], y[te_se])            # all ADL -> far only
                c = metrics(w, Z[se06_f], y[se06_f])          # all falls -> recall only
                rows.append(dict(exp=2, seed=seed, federation=tag, rho=round(rho, 3), method=m,
                                 sa_recall=a["recall"], sa_far=a["far"], sa_aucpr=a["aucpr"],
                                 se_adl_far=b["far"], se06_fall_recall=c["recall"]))
            print("exp2", seed, tag, flush=True)
    return rows


def summarize(rows, keys, cols):
    out = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    table = []
    for k, rs in out.items():
        d = dict(zip(keys, k))
        for c in cols:
            v = np.array([r[c] for r in rs], float)
            d[c] = f"{np.nanmean(v):.3f}±{np.nanstd(v):.3f}"
        table.append(d)
    return table


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def selfcheck():
    # logistic grad matches finite differences
    rng = np.random.default_rng(0); X = rng.normal(size=(50, 4)); y = rng.integers(0, 2, 50); w = rng.normal(size=4)
    loss = lambda w: -np.mean(y * np.log(sig(X @ w)) + (1 - y) * np.log(1 - sig(X @ w))) + LAM / 2 * w @ w
    num = np.array([(loss(w + e) - loss(w - e)) / 2e-6 for e in np.eye(4) * 1e-6])
    assert np.allclose(num, grad(w, X, y), atol=1e-6)
    m = metrics(np.array([1.0]), np.array([[1.], [2.], [-1.]]), np.array([1, 1, 0]))
    assert m["recall"] == 1 and m["far"] == 0 and m["aucpr"] == 1


if __name__ == "__main__":
    selfcheck()
    X, y, subj, trial = load(sys.argv[1] if len(sys.argv) > 1 else "")
    print("windows", X.shape, "fall frac (SA)", y[np.char.startswith(subj.astype(str), "SA")].mean())
    r1 = exp1(X, y, subj, trial); write_csv(os.path.join(OUT, "exp1_raw.csv"), r1)
    t1 = summarize(r1, ["pi_target", "rho", "method"], ["pi_train", "recall", "far", "aucpr", "acc"])
    write_csv(os.path.join(OUT, "exp1_summary.csv"), t1)
    r2 = exp2(X, y, subj, trial); write_csv(os.path.join(OUT, "exp2_raw.csv"), r2)
    t2 = summarize(r2, ["federation", "method"], ["rho", "sa_recall", "sa_far", "sa_aucpr", "se_adl_far", "se06_fall_recall"])
    write_csv(os.path.join(OUT, "exp2_summary.csv"), t2)
    print("done")
