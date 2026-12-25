"""Predict with a trained detector.

  python src/predict_windows.py --run results/<run> --k 1                          validation rows
  python src/predict_windows.py --run results/<run> --k 1 --test data/testp2.json  test file

--k is the number of windows read per text. We use 1, the start of the text, as in training.
The output goes to results/<run>_win_k1.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_submission import check  # noqa: E402
from train_clf import ROOT, build, build_args, encode, predict, report  # noqa: E402

DATA = ROOT / "data" / "processed" / "train_clean.jsonl"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(run, cfg):
    """Same loading steps as src/predict.py (which keeps them inside its main())."""
    tiny = cfg.get("tiny") == "True"
    args = build_args(cfg, tiny)
    if tiny:           # CPU pipeline check; train_clf.py itself saves no tiny weights
        tok, model = build(args, "cpu")
        model.load_state_dict(torch.load(run / "tiny.pt"))
        return tok, model, "cpu"
    if os.environ.get("AIGC_MAX_GPU_GB"):
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, float(os.environ["AIGC_MAX_GPU_GB"]) / total))
    from peft import set_peft_model_state_dict
    from peft.utils import load_peft_weights
    tok, model = build(args, "cuda")
    res = set_peft_model_state_dict(model.backbone, load_peft_weights(str(run / "adapter")))
    bad = [k for k in [*res.unexpected_keys, *res.missing_keys] if "lora" in k]
    assert not bad, f"adapter does not fit the model: {bad[:5]}"
    heads = torch.load(run / "head.pt", map_location="cuda")
    model.head.load_state_dict(heads["head"])
    model.dist.load_state_dict(heads["dist"])
    return tok, model, "cuda"


def load_val_rows(keys, data=DATA):
    """Rows of train_clean.jsonl for [(group_id, label), ...], in that order."""
    want, rows = {tuple(k) for k in keys}, {}
    assert len(want) == len(keys), "duplicate validation rows"
    for line in open(data, encoding="utf-8"):
        r = json.loads(line)
        if (r["group_id"], r["label"]) in want:
            rows[r["group_id"], r["label"]] = r
    assert len(rows) == len(want), f"{len(want) - len(rows)} validation rows not in {data}"
    return [rows[tuple(k)] for k in keys]


def write_submission(out, ids, prob, test):
    """<stem>_prob.npy, <stem>_submission.zip and, once the zip is checked, <stem>_meta.json
    (stem = test file name). Rows are in the order of the zip's prediction.json."""
    assert np.isfinite(prob).all(), "non-finite probabilities"
    out.mkdir(parents=True, exist_ok=True)
    stem, val = Path(test).stem, out / "val_prob.npy"
    assert stem != "val", "a test file named val would overwrite the validation files"
    meta = out / f"{stem}_meta.json"
    meta.unlink(missing_ok=True)       # an interrupted run leaves no valid-looking set
    np.save(out / f"{stem}_prob.npy", prob)
    pred = [{"id": i, "label": int(p)} for i, p in zip(ids, prob.argmax(1), strict=True)]
    with zipfile.ZipFile(out / f"{stem}_submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("prediction.json", json.dumps(pred))
    check(out / f"{stem}_submission.zip", test)
    meta.write_text(json.dumps({
        "test_file": str(test), "test_sha256": sha(test),
        "val_prob_sha256": sha(val) if val.exists() else None}, indent=1))


def windows(tok, texts, max_len, k, stride, min_tokens):
    """Up to k id lists per text; the first is exactly train_clf.encode's output."""
    first = encode(tok, texts, max_len)
    if k == 1:
        return [[f] for f in first]
    if tok is None:
        wins = []
        for t in texts:
            x = list(t.encode("utf-8"))
            wins.append([x[s:s + max_len]
                         for s in range(0, max(1, len(x) - max_len + stride), stride)])
    else:              # the tokenizer adds any special tokens to every window
        enc = tok(texts, truncation=True, max_length=max_len, stride=max_len - stride,
                  return_overflowing_tokens=True)
        wins = [[] for _ in texts]
        for i, ids in zip(enc["overflow_to_sample_mapping"], enc["input_ids"], strict=True):
            wins[i].append(ids)
    assert all(w[0] == f for w, f in zip(wins, first, strict=True)), "first window differs"
    return [[w[0]] + [x for x in w[1:k] if len(x) >= min_tokens] for w in wins]


def window_probs(model, wins, ks, batch, pad, device):
    """{k: mean probability over each text's first k windows}. Each window position is
    predicted in its own pass, so the first pass has predict.py's batches and values."""
    acc, cnt, out = np.zeros((len(wins), 3)), np.zeros((len(wins), 1)), {}
    for w in range(max(ks)):
        idx = [i for i, x in enumerate(wins) if len(x) > w]
        if idx:
            acc[idx] += predict(model, [wins[i][w] for i in idx], batch, pad, device,
                                device != "cpu")[0]
            cnt[idx] += 1
        if w + 1 in ks:
            out[w + 1] = (acc / cnt).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="results/<id> folder of a finished run")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3], help="max windows per text")
    ap.add_argument("--stride", type=int, default=0,
                    help="tokens between window starts; 0 = max_len (no overlap)")
    ap.add_argument("--min-tokens", type=int, default=64,
                    help="drop later windows shorter than this")
    ap.add_argument("--test", help="test file; without it: validation mode")
    ap.add_argument("--batch", type=int, default=0,
                    help="0 = as train_clf.py (validation) or predict.py (test)")
    ap.add_argument("--out", help="folder prefix, default <run>_win")
    ap.add_argument("--data", default=DATA)
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "metrics.json").read_text())["args"]
    max_len = int(cfg["max_len"])
    stride = a.stride or max_len
    if min(a.k) < 1 or not 0 < stride <= max_len:
        ap.error("need k >= 1 and 0 < stride <= max_len")
    if a.test and len(a.k) != 1:
        ap.error("test mode needs exactly one --k, chosen on validation")
    prefix = a.out or f"{str(run).rstrip('/')}_win"
    folder = {k: Path(f"{prefix}_k{k}") for k in a.k}
    setting = {"source_run": run.name, "stride": stride, "min_tokens": a.min_tokens,
               "head_sha256": sha(run / ("tiny.pt" if cfg.get("tiny") == "True" else "head.pt"))}
    if a.test:         # the test run must use the settings that were validated
        m = folder[a.k[0]] / "metrics.json"
        if m.exists():
            old = json.loads(m.read_text())["args"]
            assert all(old.get(x) == v for x, v in setting.items()), f"{m} validated {old}"
        else:
            print(f"WARNING: no validation result in {m.parent}: model loading and K are "
                  "unchecked, and src/ensemble.py will refuse these predictions")

    if a.test:
        recs = json.load(open(a.test, encoding="utf-8"))
    else:
        keys = json.loads((run / "val_ids.json").read_text())
        recs = load_val_rows(keys, a.data)
    # Same text rules as training and predict.py (a no-op for the already clean rows).
    texts = [" ".join(r["text"].split()) for r in recs]
    # A lone surrogate would crash the tokenizer; it becomes "?". No other text changes.
    texts = [t.encode("utf-8", "replace").decode("utf-8") for t in texts]
    if cfg.get("strip_markdown") == "True":
        texts = [re.sub(r"[*#`]+", "", t) for t in texts]
    tok, model, device = load_model(run, cfg)
    wins = windows(tok, texts, max_len, max(a.k), stride, a.min_tokens)
    batch = a.batch or (8 if a.test else 2 * int(cfg["batch"]))
    ks = a.k if a.test else {1, *a.k}      # validation always checks K=1 against the run
    probs = window_probs(model, wins, ks, batch, 0 if tok is None else tok.pad_token_id, device)

    if a.test:
        k = a.k[0]
        write_submission(folder[k], [r["id"] for r in recs], probs[k], a.test)
        summary = {}
    else:
        n = np.bincount([len(w) for w in wins])
        print("texts by window count:", {i: int(c) for i, c in enumerate(n) if c})
        y = np.array([r["label"] for r in recs])
        ref = np.load(run / "val_prob.npy")     # guards against wrong rows or wrong weights
        same = (ref.argmax(1) == probs[1].argmax(1)).mean()
        print(f"K=1 vs val_prob.npy: max diff {np.abs(ref - probs[1]).max():.2g}, "
              f"same label {same:.2%}")
        assert same >= 0.99, "K=1 does not reproduce the run's validation predictions"
        summary = {}
        for k in a.k:
            res = report(recs, probs[k])
            summary.update({f"k{k}_{name}": v for name, v in res.items()})
            line = f"K={k}  " + "  ".join(f"{name} {v['macro_f1']:.4f}" for name, v in res.items())
            if k > 1:
                one, now = probs[1].argmax(1) == y, probs[k].argmax(1) == y
                line += f"  | vs K=1: {(now & ~one).sum()} fixed, {(one & ~now).sum()} broken"
            print(line)
            folder[k].mkdir(parents=True, exist_ok=True)
            np.save(folder[k] / "val_prob.npy", probs[k])
            (folder[k] / "val_ids.json").write_text(json.dumps(keys))
            (folder[k] / "metrics.json").write_text(json.dumps(
                {"args": {**setting, "k": k}, "results": res}, indent=1))
    if os.environ.get("EXP_DIR"):      # src/runner.py expects a metrics.json per job
        (Path(os.environ["EXP_DIR"]) / "metrics.json").write_text(json.dumps(
            {"args": {k: str(v) for k, v in vars(a).items()}, "results": summary}, indent=1))


if __name__ == "__main__":
    main()
