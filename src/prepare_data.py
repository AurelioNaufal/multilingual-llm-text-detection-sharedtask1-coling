"""Clean train.json and split it into ten folds.

Writes data/processed/train_clean.jsonl (one text per line) and prepare_report.json (what was
dropped and why). The three texts of a group always get the same fold.
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [("human_written_text", 0), ("llm_generated_text", 1), ("llm_refined_text", 2)]
MIN_CHARS = 200          # shorter outputs are mostly refusals / truncated replies
N_FOLDS = 10
SEED = 42

# Function words that are distinctive between the Latin-script languages.
STOP = {
    "en": "the and of to is that was with for it are this",
    "fr": "le les des et est une dans que pour du sur au",
    "de": "der die und das ist nicht mit den ein von zu auf",
    "pt": "não uma os para com em do da que é no ao",
    "es": "el los las una por con del que y es en al",
}
STOP = {k: frozenset(v.split()) for k, v in STOP.items()}
SCRIPTS = {
    "ru": re.compile(r"[\u0400-\u04ff]"),
    "ar": re.compile(r"[\u0600-\u06ff]"),
    "zh": re.compile(r"[\u4e00-\u9fff]"),
}
LATIN = re.compile(r"[A-Za-z\u00c0-\u024f]")


def detect_lang(text):
    s = text[:3000]
    counts = {k: len(p.findall(s)) for k, p in SCRIPTS.items()}
    # A CJK or Arabic character carries more than a Latin letter, so weight Latin down.
    best = max(counts, key=counts.get)
    if counts[best] > 0.3 * len(LATIN.findall(s)) and counts[best] > 0:
        return best
    words = collections.Counter(re.findall(r"\w+", s.lower()))
    return max(STOP, key=lambda k: sum(words[w] for w in STOP[k]))


def normalise(text):
    return re.sub(r"\s+", " ", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=ROOT / "data" / "train.json")
    ap.add_argument("--out", default=ROOT / "data" / "processed")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    groups = json.load(open(args.train, encoding="utf-8"))
    dropped = collections.Counter()
    examples = collections.defaultdict(list)
    kept = collections.defaultdict(list)
    for g in groups:
        texts = [normalise(g[f]) for f, _ in FIELDS]
        langs = [detect_lang(t) for t in texts]
        reason = None
        if min(map(len, texts)) < MIN_CHARS:
            reason = "text_too_short"
        elif len(set(langs)) > 1:
            reason = "mixed_language_group"
        elif texts[0] == texts[2]:
            reason = "refined_identical_to_human"
        if reason:
            dropped[reason] += 1
            if len(examples[reason]) < 15:
                examples[reason].append(
                    {"group_id": g["group_id"], "langs": langs,
                     "lens": [len(t) for t in texts],
                     "shortest": min(texts, key=len)[:160]})
            continue
        kept[langs[0]].append((g["group_id"], texts))

    rng = random.Random(SEED)
    n = collections.Counter()
    with open(out / "train_clean.jsonl", "w", encoding="utf-8") as fh:
        for lang in sorted(kept):
            rows = kept[lang]
            rng.shuffle(rows)
            for i, (gid, texts) in enumerate(rows):
                n[lang] += 1
                for (_, label), t in zip(FIELDS, texts):
                    fh.write(json.dumps({"group_id": gid, "lang": lang, "label": label,
                                         "fold": i % N_FOLDS, "text": t},
                                        ensure_ascii=False) + "\n")
    report = {"groups_in": len(groups), "groups_kept": sum(n.values()),
              "kept_per_lang": dict(n), "dropped": dict(dropped),
              "min_chars": MIN_CHARS, "folds": N_FOLDS, "seed": SEED,
              "examples": examples}
    json.dump(report, open(out / "prepare_report.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=1))
    for k, v in examples.items():
        print("\n##", k)
        for e in v[:6]:
            print(e)


if __name__ == "__main__":
    main()
