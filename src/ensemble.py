"""Load saved predictions and average several runs.

The submitted system uses one model, so only load() is needed (by exp_surface.py).
  python src/ensemble.py --runs results/run1 results/run2 --out results/mean
  python src/ensemble.py --weights results/mean/weights.json --test data/testp2.json
"""
import argparse
import json
import random
import sys
import zipfile
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_windows import DATA, load_val_rows, sha, write_submission  # noqa: E402
from train_clf import report  # noqa: E402


def load(run, test=None):
    """{key: probability row}; key = (group_id, label) for validation, test id for test."""
    run, stem = Path(run), Path(test).stem if test else "val"
    if not test:
        prob = np.load(run / "val_prob.npy")
        keys = [tuple(k) for k in json.loads((run / "val_ids.json").read_text())]
    else:
        m = run / f"{stem}_meta.json"
        if not m.exists():
            raise SystemExit(f"{run} has no predictions for {test}: run src/predict_windows.py "
                             "(or src/ensemble.py) --test on it")
        meta = json.loads(m.read_text())
        if meta["test_sha256"] != sha(test):
            raise SystemExit(f"{m}: made from a different version of {test}, predict again")
        if meta["val_prob_sha256"] != sha(run / "val_prob.npy"):
            raise SystemExit(f"{m}: made before the current validation result, predict again")
        prob = np.load(run / f"{stem}_prob.npy")
        with zipfile.ZipFile(run / f"{stem}_submission.zip") as z:
            pred = json.loads(z.read("prediction.json"))
        keys = [p["id"] for p in pred]
        assert [p["label"] for p in pred] == prob.argmax(1).tolist(), \
            f"{run}: {stem} zip and probabilities are from different predictions"
    assert prob.shape == (len(keys), 3) and np.isfinite(prob).all(), f"{run}: {prob.shape}"
    assert np.abs(prob.sum(1) - 1).max() < 1e-2, f"{run}: rows are not probabilities"
    assert len(set(keys)) == len(keys), f"{run}: duplicate keys"
    return dict(zip(keys, prob.astype(np.float64)))


def macro_f1(y, p):
    c = np.bincount(3 * y + p, minlength=9).reshape(3, 3)
    return float(np.mean(2 * c.diagonal() / np.maximum(1, c.sum(0) + c.sum(1))))


def grid(n, step):
    """Weight vectors summing to 1; equal weights first, then by distance from equal, so
    ties go to the most even weights. Includes every single run."""
    m = round(1 / step)
    if (m + 1) ** n > 2e6:
        raise SystemExit(f"grid too large for {n} runs: use a larger --step")
    g = [np.array(w) / m for w in product(range(m + 1), repeat=n) if sum(w) == m]
    eq = np.full(n, 1 / n)
    return [eq] + sorted(g, key=lambda w: float(((w - eq) ** 2).sum()))


def cv_labels(P, y, group, lang, W, folds, seed):
    """Labels for each row from weights chosen on the other folds (folds split by group,
    balanced over languages)."""
    fold = {}
    rng = random.Random(seed)
    for la in sorted(set(lang)):
        gs = sorted({g for g, x in zip(group, lang) if x == la})
        rng.shuffle(gs)
        fold.update({g: i % folds for i, g in enumerate(gs)})
    f = np.array([fold[g] for g in group])
    preds = [np.tensordot(w, P, 1).argmax(1) for w in W]
    out, picks = np.zeros(len(y), int), []
    for k in range(folds):
        tr = f != k
        best = int(np.argmax([macro_f1(y[tr], p[tr]) for p in preds]))
        out[~tr] = preds[best][~tr]
        picks.append(W[best].round(3).tolist())
    return out, picks


def show(name, res):
    print(f"{name:<34}" + "  ".join(f"{k} {v['macro_f1']:.4f}" for k, v in res.items()))


def validate(a):
    runs = [str(Path(r)) for r in a.runs]
    assert len(set(runs)) == len(runs), "a run is listed twice"
    V = [load(r) for r in runs]
    keys = sorted(set.intersection(*map(set, V)))
    if any(len(v) != len(keys) for v in V):
        msg = f"validation rows differ: {[len(v) for v in V]} rows, {len(keys)} in common"
        if not a.intersect or not keys:
            raise SystemExit(msg + ("" if a.intersect else "; --intersect uses the common rows"))
        print(msg)
    rows = load_val_rows(keys, a.data)
    P = np.array([[v[k] for k in keys] for v in V])            # run, row, class
    y = np.array([r["label"] for r in rows])
    group, lang = [r["group_id"] for r in rows], [r["lang"] for r in rows]
    print(f"{len(rows)} validation texts, {len(set(group))} groups")
    singles = {r: report(rows, p) for r, p in zip(runs, P)}
    for r, v in zip(runs, V):          # probabilities and val_ids.json must belong together
        m = json.loads((Path(r) / "metrics.json").read_text())
        if len(v) == len(keys):
            assert singles[r]["all"]["confusion"] == \
                m.get("results_in_sample", m["results"])["all"]["confusion"], \
                f"{r}: saved predictions do not reproduce its metrics.json"
    for r, res in singles.items():
        show(Path(r).name, res)
    eq = np.full(len(runs), 1 / len(runs))
    weights, how, cv = eq, "equal", None
    show("equal weights", report(rows, np.tensordot(eq, P, 1)))
    if a.grid:
        W = grid(len(runs), a.step)
        score = [macro_f1(y, np.tensordot(w, P, 1).argmax(1)) for w in W]
        best = W[int(np.argmax(score))]
        out, picks = cv_labels(P, y, group, lang, W, a.folds, a.seed)
        res = report(rows, np.eye(3)[out])
        show(f"grid best {best.round(3).tolist()}", report(rows, np.tensordot(best, P, 1)))
        show("grid, cross-validated", res)
        print("  (grid best is optimistic; compare the cross-validated line with equal weights)")
        print("  weights chosen per fold:", picks)
        cv = {"macro_f1": res["all"]["macro_f1"], "folds": a.folds, "fold_weights": picks,
              "grid_best_in_sample": round(max(score), 4), "grid_best": best.tolist()}
        if macro_f1(y, out) > score[0]:
            weights, how = best, "grid"
        print("saved:", how, "weights")
    prob = np.tensordot(weights, P, 1)
    # "results" is what gets quoted, so for searched weights it is the cross-validated score
    in_sample = report(rows, prob)
    final = {"results": in_sample} if how == "equal" else \
        {"results": res, "results_in_sample": in_sample}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "val_prob.npy", prob.astype(np.float32))
    (out / "val_ids.json").write_text(json.dumps(keys))
    (out / "weights.json").write_text(json.dumps({"how": how, "runs": [
        {"run": r, "weight": float(w),
         "val_prob_sha256": sha(Path(r) / "val_prob.npy")}
        for r, w in zip(runs, weights)]}, indent=1))
    (out / "metrics.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(a).items()}, "weights": how, **final,
        "cross_validated": cv, "runs": singles}, indent=1))
    print("->", out / "weights.json")


def test(a):
    spec = json.loads(Path(a.weights).read_text())["runs"]
    ids = [r["id"] for r in json.load(open(a.test, encoding="utf-8"))]
    prob = np.zeros((len(ids), 3))
    for s in spec:
        assert sha(Path(s["run"]) / "val_prob.npy") == s["val_prob_sha256"], \
            f"{s['run']} changed since the weights were chosen"
        if s["weight"] == 0:
            continue
        T = load(s["run"], a.test)
        if T.keys() != set(ids):
            raise SystemExit(f"{s['run']}: predicted ids differ from {a.test}")
        prob += s["weight"] * np.array([T[i] for i in ids])
    out = Path(a.out or Path(a.weights).parent)
    write_submission(out, ids, prob.astype(np.float32), a.test)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", help="validation mode: run folders to combine")
    ap.add_argument("--out", help="output folder (test mode default: next to weights.json)")
    ap.add_argument("--intersect", action="store_true",
                    help="use the common validation rows when the runs' rows differ")
    ap.add_argument("--grid", action="store_true", help="search weights on validation data")
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--weights", help="test mode: weights.json from validation mode")
    ap.add_argument("--test", help="test mode: test file (only its ids are used)")
    a = ap.parse_args()
    if a.runs and a.out and not a.weights and not a.test:
        validate(a)
    elif a.weights and a.test and not a.runs:
        test(a)
    else:
        ap.error("use either --runs with --out, or --weights with --test")


if __name__ == "__main__":
    main()
