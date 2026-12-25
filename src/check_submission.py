"""Check the format of a prediction zip against the test file (only its ids are used).

  python src/check_submission.py <folder>/testp2_submission.zip data/testp2.json
"""
import json
import sys
import zipfile
from collections import Counter


def problems(zip_path, test_path):
    ids = [r["id"] for r in json.load(open(test_path, encoding="utf-8"))]
    try:
        with zipfile.ZipFile(zip_path) as z:
            names = z.namelist()
            if names != ["prediction.json"]:
                return [f"zip must hold only prediction.json at its root, found {names[:5]}"]
            pred = json.loads(z.read("prediction.json").decode("utf-8"))
    except (zipfile.BadZipFile, ValueError) as e:
        return [f"unreadable: {e}"]
    if not isinstance(pred, list) or not all(isinstance(p, dict) for p in pred):
        return ["prediction.json is not a list of objects"]
    err = []
    bad = [p for p in pred if set(p) != {"id", "label"}]
    if bad:
        err.append(f"{len(bad)} records without exactly the fields id and label, "
                   f"e.g. fields {sorted(bad[0])}")
    # type() and not isinstance(): true/false and 1.0 are not integer labels
    bad = [p.get("label") for p in pred
           if type(p.get("label")) is not int or p["label"] not in (0, 1, 2)]
    if bad:
        err.append(f"{len(bad)} labels are not an integer 0-2, e.g. {bad[0]!r}")
    got, want = Counter(repr(p.get("id")) for p in pred), Counter(map(repr, ids))
    for what, d in [("duplicate ids in prediction", [i for i, n in got.items() if n > 1]),
                    ("duplicate ids in test file", [i for i, n in want.items() if n > 1]),
                    ("test ids without prediction", list(want.keys() - got.keys())),
                    ("predicted ids not in test file", list(got.keys() - want.keys()))]:
        if d:
            err.append(f"{len(d)} {what}, e.g. {d[0]}")
    return err


def check(zip_path, test_path):
    err = problems(zip_path, test_path)
    if err:
        raise SystemExit(f"INVALID {zip_path}\n  " + "\n  ".join(err))
    print("OK", zip_path)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    check(*sys.argv[1:])
