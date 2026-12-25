"""Surface features: 37 simple counts per text, a gradient boosting model on them, and the
mix with the detector: argmax((1-w) log p_detector + w log p_surface). Runs on the CPU.

  python src/exp_surface.py --stats --out results/surface_stats            count the features in the training set
  python src/exp_surface.py --weight 0.2 --runs results/<run> --out results/fusion
  python src/exp_surface.py --fused results/fusion/<run>_fused --test data/testp2.json

The surface model is never trained on the validation rows of the run.
"""
import argparse
import json
import os
import re
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")

import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble import load  # noqa: E402
from predict_windows import DATA, sha, write_submission  # noqa: E402
from train_clf import report  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
PUNCT = r"[،,.؛;:؟?!。，；：！？]"

# Counts per 1,000 characters
PER_1000 = {
    "em_dash": "—", "en_dash": "–", "spaced_hyphen": " - ", "curly_quote": "[“”„«»「」]",
    "straight_quote": '["]', "apostrophe": "'", "curly_apostrophe": "’", "ellipsis_char": "…",
    "three_dots": r"\.\.\.", "colon": "[:：]", "semicolon": "[;；؛]", "comma": "[,،，、]",
    "period": "[.。]", "exclamation": "[!！]", "question": "[?？؟]", "paren": "[()（）]",
    "symbol": r"[\[\]{}|/\\_<>=+&%$@~^]", "md_bold": r"\*\*", "md_hash": "#",
    "md_star": r"(?<!\*)\*(?!\*)", "digit": r"\d",
    "invisible": "[\u00a0\u200b-\u200f\ufeff\u202a-\u202e\u2028\ufffd]",
    "url": "https?|www|@", "emoji": "[\U0001F300-\U0001FAFF\u2600-\u27BF]"}
# The other 13. NAMES fixes the column order
OTHER = {
    "space_before_punct": "share of punctuation marks preceded by a space",
    "no_space_after_punct": "share of punctuation marks followed directly by a letter or digit",
    "double_space": "double spaces per word; always 0, whitespace is normalised first",
    "double_punct": "pairs of adjacent punctuation marks per punctuation mark",
    "ends_with_punct": "1 if the text ends with sentence punctuation, a quote or a bracket",
    "starts_upper": "1 if the first character is upper case",
    "starts_letter": "1 if the first character is a letter",
    "distinct_words": "distinct words / words (split at spaces)",
    "sent_len_mean": "mean characters between sentence-ending marks",
    "sent_len_cv": "standard deviation / mean of those lengths",
    "n_sentences": "number of such stretches",
    "zip_ratio": "zlib-compressed bytes / bytes", "log_chars": "log of the character count"}
NAMES = (["space_before_punct", "no_space_after_punct", "double_space", "double_punct",
          "ends_with_punct", "starts_upper", "starts_letter"]
         + list(PER_1000)[:22]
         + ["distinct_words", "sent_len_mean", "sent_len_cv", "n_sentences", "zip_ratio",
            "log_chars"]
         + list(PER_1000)[22:])


def clean(text):
    """The whitespace rule of src/prepare_data.py, so test texts match the training rows."""
    return re.sub(r"\s+", " ", text).strip()


def features(text):
    t = clean(text)
    n = max(1, len(t))
    words = t.split()
    n_words = max(1, len(words))

    def count(pattern):
        return len(re.findall(pattern, t))

    n_punct = max(1, count(PUNCT))
    sent = [len(s) for s in re.split(r"[.!?؟。！？]+", t) if s.strip()] or [len(t)]
    mean = float(np.mean(sent))
    raw = t.encode("utf-8", "replace")
    rate = {k: 1000 * count(p) / n for k, p in PER_1000.items()}
    f = {
        "space_before_punct": count(r"\s" + PUNCT) / n_punct,
        "no_space_after_punct": count(PUNCT + r"(?=\w)") / n_punct,
        "double_space": count(r"  +") / n_words,      # always 0 after clean()
        "double_punct": count(PUNCT + PUNCT) / n_punct,
        "ends_with_punct": float(bool(re.search(r"[.!?؟。！？\"”»)\]]\s*$", t))),
        "starts_upper": float(t[:1].isupper()), "starts_letter": float(t[:1].isalpha()),
        "distinct_words": len(set(words)) / n_words,
        "sent_len_mean": mean, "sent_len_cv": float(np.std(sent)) / max(1, mean),
        "n_sentences": len(sent),
        "zip_ratio": len(zlib.compress(raw, 9)) / max(1, len(raw)), "log_chars": np.log(n),
        **rate}
    return [f[k] for k in NAMES]


def matrix(texts):
    with Pool(4) as pool:
        return np.array(pool.map(features, texts, chunksize=500), dtype=np.float32)


def fuse(p_llm, p_surface, w):
    s = (1 - w) * np.log(p_llm + 1e-6) + w * np.log(p_surface + 1e-6)
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def split_of(run):
    """("lang", x) or ("fold", k): what the run's training left out."""
    a = json.loads((Path(run) / "metrics.json").read_text())["args"]
    if "source_run" in a:                              # a folder of predict_windows.py
        a = json.loads((RESULTS / a["source_run"] / "metrics.json").read_text())["args"]
    if a["holdout_lang"] != "None":
        return "lang", a["holdout_lang"]
    return "fold", int(a["fold"])


def fit(split, F, rows):
    kind, value = split
    tr = np.array([r[kind] != value for r in rows])
    assert 0 < tr.sum() < len(rows), f"nothing held out for {split}"
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0)
    return model.fit(F[tr], np.array([r["label"] for r in rows])[tr]), tr


def paired_ci(y, group, a, b, n=2000):
    """95% bootstrap interval, resampling groups, of macro-F1(a) - macro-F1(b)."""
    u, inv = np.unique(group, return_inverse=True)
    C = []
    for h in (a, b):
        c = np.zeros((len(u), 9))
        np.add.at(c, (inv, 3 * y + h), 1)
        C.append(c)
    w = np.random.default_rng(0).multinomial(len(u), np.full(len(u), 1 / len(u)), n)
    f = [(2 * np.einsum("nii->ni", c) / np.maximum(1, c.sum(1) + c.sum(2))).mean(1)
         for c in ((w @ x).reshape(-1, 3, 3) for x in C)]
    return np.quantile(f[0] - f[1], [0.025, 0.975]).round(4).tolist()


def write_stats(F, rows, path):
    """Feature statistics, plus <path>.json with definitions, text counts and versions."""
    import platform
    import sklearn
    n = {}
    for r in rows:
        k = n.setdefault(r["lang"], [0, 0, 0])
        k[r["label"]] += 1
    path.with_suffix(".json").write_text(json.dumps({
        "data": str(DATA.name), "data_sha256": sha(DATA),
        "texts_per_language_human_generated_refined": n,
        "punctuation_marks": PUNCT,
        "definitions": {k: OTHER.get(k) or f"matches of {PER_1000[k]} per 1,000 characters"
                        for k in NAMES},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__}}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    y, lang = np.array([r["label"] for r in rows]), np.array([r["lang"] for r in rows])
    with open(path, "w", encoding="utf-8") as out:
        out.write("feature,lang,mean_human,mean_generated,mean_refined,"
                  "share_nonzero_human,share_nonzero_generated,share_nonzero_refined\n")
        for j, name in enumerate(NAMES):
            for la in ["all", *sorted(set(lang))]:
                v = [F[(y == k) & ((lang == la) | (la == "all")), j] for k in range(3)]
                out.write(",".join([name, la, *(f"{x.mean():.5g}" for x in v),
                                    *(f"{(x != 0).mean():.4f}" for x in v)]) + "\n")


def read_rows():
    return [json.loads(line) for line in open(DATA, encoding="utf-8")]


def validate(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    F = matrix([r["text"] for r in rows])
    if a.stats:
        write_stats(F, rows, out / "surface_stats.csv")
    at = {(r["group_id"], r["label"]): i for i, r in enumerate(rows)}
    models, summary, detail = {}, {}, {}
    for run in map(Path, a.runs):
        split = split_of(run)
        if split not in models:
            models[split] = fit(split, F, rows)
        model, tr = models[split]
        saved = load(run)
        i = np.array([at[k] for k in saved])
        assert not tr[i].any(), f"{run}: validation rows in the surface model's training data"
        val, p = [rows[j] for j in i], np.array(list(saved.values()))
        q = model.predict_proba(F[i])
        prob = fuse(p, q, a.weight).astype(np.float32)
        y, g = np.array([r["label"] for r in val]), np.array([r["group_id"] for r in val])
        res, alone, surf = report(val, prob), report(val, p), report(val, q)
        ci = paired_ci(y, g, prob.argmax(1), p.argmax(1))
        print(f"{run.name}  ({split[0]} {split[1]} held out, {len(val)} texts)\n"
              f"  LLM {alone['all']['macro_f1']:.4f}  surface {surf['all']['macro_f1']:.4f}  "
              f"fused {res['all']['macro_f1']:.4f}  95% CI of the gain {ci}\n  per language: "
              + "  ".join(f"{k} {alone[k]['macro_f1']:.4f}->{v['macro_f1']:.4f}"
                          for k, v in res.items() if k != "all"), flush=True)
        d = out / f"{run.name}_fused"
        d.mkdir(exist_ok=True)
        np.save(d / "val_prob.npy", prob)
        (d / "val_ids.json").write_text(json.dumps([list(k) for k in saved]))
        (d / "metrics.json").write_text(json.dumps({"args": {
            "llm_run": str(run), "weight": a.weight, "split": split,
            "llm_val_prob_sha256": sha(run / "val_prob.npy"), "data_sha256": sha(DATA)},
            "results": res, "llm_alone": alone, "surface_alone": surf, "gain_ci95": ci},
            indent=1))
        summary[run.name] = res["all"]
        detail[run.name] = {"llm": alone["all"]["macro_f1"], "gain_ci95": ci}
    (out / "metrics.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(a).items()}, "results": summary,
        "comparison": detail}, indent=1))


def test(a):
    fused = Path(a.fused)
    m = json.loads((fused / "metrics.json").read_text())["args"]
    run = Path(m["llm_run"])
    assert sha(DATA) == m["data_sha256"], "training data changed since validation"
    assert sha(run / "val_prob.npy") == m["llm_val_prob_sha256"], f"{run} changed"
    rows = read_rows()
    F = matrix([r["text"] for r in rows])
    model, _ = fit(tuple(m["split"]), F, rows)
    # The refitted model must give the validated predictions again
    at = {(r["group_id"], r["label"]): i for i, r in enumerate(rows)}
    val, old = load(run), load(fused)
    assert list(val) == list(old)
    again = fuse(np.array(list(val.values())),
                 model.predict_proba(F[[at[k] for k in val]]), m["weight"])
    diff = np.abs(again - np.array(list(old.values()))).max()
    print(f"validation reproduced: max diff {diff:.2g}")
    assert diff < 1e-3, "the refitted surface model differs from the validated one"
    recs = json.load(open(a.test, encoding="utf-8"))
    p = load(run, a.test)
    ids = [r["id"] for r in recs]
    assert list(p) == ids, "LLM predictions are for other ids"
    q = model.predict_proba(matrix([r["text"] for r in recs]))
    prob = fuse(np.array(list(p.values())), q, m["weight"]).astype(np.float32)
    write_submission(fused, ids, prob, a.test)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", help="validation mode: prediction folders")
    ap.add_argument("--weight", type=float, help="validation mode: share of the surface model")
    ap.add_argument("--out", help="validation mode: output folder")
    ap.add_argument("--stats", action="store_true",
                    help="also write surface_stats.csv: every feature by language and class")
    ap.add_argument("--fused", help="test mode: a folder written by validation mode")
    ap.add_argument("--test", help="test mode: test file")
    a = ap.parse_args()
    if a.runs and a.out and a.weight is not None and not a.fused and not a.test:
        assert 0 <= a.weight <= 1
        validate(a)
    elif a.stats and a.out and not (a.runs or a.fused or a.test):
        Path(a.out).mkdir(parents=True, exist_ok=True)
        rows = read_rows()
        write_stats(matrix([r["text"] for r in rows]), rows, Path(a.out) / "surface_stats.csv")
    elif a.fused and a.test and not a.runs:
        test(a)
    else:
        ap.error("use --runs, --weight and --out; --stats and --out; or --fused and --test")


if __name__ == "__main__":
    main()
