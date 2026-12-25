"""Train the detector: a 4-bit language model with LoRA and a linear layer with three outputs.

  --fold 0            validate on fold 0
  --holdout-lang ar   leave Arabic out of training and validate on it
  --train-all         also train on the validation fold (used for the submitted model)

Quick test on the CPU, without downloading a model:
  python src/train_clf.py --tiny --holdout-lang pt --groups-per-lang 8 --out /tmp/tiny
"""
import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


class Classifier(nn.Module):
    """Mean-pooled backbone with a float32 linear head."""

    def __init__(self, backbone, hidden, n_labels=3, attn_mask=True):
        super().__init__()
        self.backbone = backbone
        self.attn_mask = attn_mask
        self.head = nn.Linear(hidden, n_labels)
        self.dist = nn.Linear(hidden, 1)     # distance from the human original

    def forward(self, input_ids, attention_mask):
        # Padding is on the right and attention is causal, so real tokens never see padding and
        # the pooling below ignores it: the backbone mask can be dropped (--no-attn-mask),
        # which lets SDPA use its is_causal path for padded batches too.
        h = self.backbone(input_ids=input_ids,
                          attention_mask=attention_mask if self.attn_mask else None,
                          use_cache=False).last_hidden_state.float()
        m = attention_mask.unsqueeze(-1).float()
        v = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(v), self.dist(v).squeeze(-1)


def lora_targets(backbone):
    """Every linear layer type in the backbone. Qwen3.5 mixes standard attention with
    linear-attention layers (in_proj_*, out_proj), so a fixed q/k/v/o list misses 24 of 32."""
    return sorted({n.split(".")[-1] for n, m in backbone.named_modules()
                   if isinstance(m, nn.Linear)})


def truncate(base, n):
    """Keep only the first n decoder layers (0 = all); the final norm stays."""
    if n:
        assert 0 < n <= len(base.layers), n
        # config.num_hidden_layers stays: transformers 5 rejects a value that differs from the
        # length of config.layer_types, and the forward pass only loops over base.layers
        base.layers = base.layers[:n]


def set_checkpointing(base, n):
    """Checkpoint only the first n decoder layers (n < 0: all, 0: none). Exact same gradients;
    fewer checkpointed layers = less recomputation, more memory."""
    layers = base.layers
    if hasattr(base, "activation_checkpointing_enable"):      # renamed in transformers 5.23
        base.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    for i, layer in enumerate(layers):
        layer.gradient_checkpointing = n < 0 or i < n


BUILD_OPTS = ("no_attn_mask", "bf16_frozen", "single_quant", "no_quant", "lora_modules",
              "n_layers")


def build_args(cfg, tiny=False):
    """Arguments of build() from the "args" of a finished run's metrics.json (all strings);
    options that older runs did not record keep their defaults."""
    import ast
    a = argparse.Namespace(model=cfg["model"], rank=int(cfg["rank"]), tiny=tiny)
    for k in BUILD_OPTS:
        if k in cfg:
            setattr(a, k, ast.literal_eval(cfg[k]))
    return a


def build(args, device):
    """Speed options are read with getattr so that callers which only know
    model/rank/tiny (older predict.py) get the original behaviour."""
    from transformers import AutoModel, AutoTokenizer
    opt = lambda k, d: getattr(args, k, d)
    mask = not opt("no_attn_mask", False)
    if args.tiny:
        from transformers import Qwen3Config, Qwen3Model
        cfg = Qwen3Config(vocab_size=256, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=2, num_attention_heads=2,
                          num_key_value_heads=2, head_dim=16)
        base = Qwen3Model(cfg)
        truncate(base, opt("n_layers", 0))
        if opt("ckpt_layers", -1) >= 0:
            set_checkpointing(base, args.ckpt_layers)
        return None, Classifier(base, 32, attn_mask=mask).to(device)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q = None
    if not opt("no_quant", False):
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=not opt("single_quant", False),
                               bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModel.from_pretrained(args.model, quantization_config=q,
                                     dtype=torch.bfloat16, device_map={"": device})
    base = getattr(base, "language_model", base)      # text tower of multimodal models
    truncate(base, opt("n_layers", 0))
    n_ckpt = opt("ckpt_layers", -1)
    if q is None or opt("bf16_frozen", False):
        # Frozen embeddings and norms stay bf16 (RMSNorm still computes in fp32 internally).
        for p in base.parameters():
            p.requires_grad = False
        set_checkpointing(base, n_ckpt)
    else:
        base = prepare_model_for_kbit_training(
            base, gradient_checkpointing_kwargs={"use_reentrant": False})
        if n_ckpt >= 0:
            set_checkpointing(base, n_ckpt)
    layers = base.layers
    base = get_peft_model(base, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=opt("lora_dropout", 0.05),
        target_modules=opt("lora_modules", None) or lora_targets(base)))
    base.print_trainable_parameters()
    if opt("compile", False):
        for layer in layers:
            layer.compile(dynamic=None)
    return tok, Classifier(base, base.config.hidden_size, attn_mask=mask).to(device)


def encode(tok, texts, max_len):
    if tok is None:
        return [list(t.encode("utf-8")[:max_len]) for t in texts]
    return tok(texts, truncation=True, max_length=max_len)["input_ids"]


def batches(ids, size, shuffle, rng):
    order = list(range(len(ids)))
    if shuffle:                      # length buckets inside shuffled windows
        rng.shuffle(order)
        win = size * 50
        order = [i for s in range(0, len(order), win)
                 for i in sorted(order[s:s + win], key=lambda j: len(ids[j]))]
    else:
        order.sort(key=lambda j: len(ids[j]))
    out = [order[s:s + size] for s in range(0, len(order), size)]
    if shuffle:
        rng.shuffle(out)
    return out


def collate(ids, idx, pad, device):
    n = max(len(ids[i]) for i in idx)
    x = torch.full((len(idx), n), pad, dtype=torch.long)
    m = torch.zeros((len(idx), n), dtype=torch.long)
    for r, i in enumerate(idx):
        x[r, :len(ids[i])] = torch.tensor(ids[i])
        m[r, :len(ids[i])] = 1
    return x.to(device), m.to(device)


@torch.no_grad()
def predict(model, ids, size, pad, device, amp):
    model.eval()
    out = np.zeros((len(ids), 3), dtype=np.float32)
    dist = np.zeros(len(ids), dtype=np.float32)
    for idx in batches(ids, size, False, None):
        x, m = collate(ids, idx, pad, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            logits, d = model(x, m)
        out[idx] = logits.float().softmax(-1).cpu().numpy()
        dist[idx] = d.float().cpu().numpy()
    return out, dist


def report(rows, prob):
    y = np.array([r["label"] for r in rows])
    p = prob.argmax(1)
    lang = np.array([r["lang"] for r in rows])
    res = {}
    for name, sel in [("all", np.ones(len(y), bool))] + [(l, lang == l) for l in sorted(set(lang))]:
        res[name] = {
            "n": int(sel.sum()),
            "macro_f1": round(float(f1_score(y[sel], p[sel], average="macro",
                                             labels=[0, 1, 2], zero_division=0)), 4),
            "f1_hwt_lgt_hlt": [round(float(v), 4) for v in f1_score(
                y[sel], p[sel], average=None, labels=[0, 1, 2], zero_division=0)],
            "confusion": confusion_matrix(y[sel], p[sel], labels=[0, 1, 2]).tolist()}
    return res


def save_weights(model, folder):
    folder.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(folder / "adapter")
    torch.save({"head": model.head.state_dict(), "dist": model.dist.state_dict()},
               folder / "head.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "processed" / "train_clean.jsonl")
    ap.add_argument("--model")
    ap.add_argument("--out", default=os.environ.get("EXP_DIR"),
                    help="default: $EXP_DIR set by src/runner.py")
    ap.add_argument("--holdout-lang")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--groups-per-lang", type=int, default=0, help="0 = all")
    ap.add_argument("--val-groups", type=int, default=200, help="per language")
    ap.add_argument("--train-all", action="store_true",
                    help="also train on --fold. The validation rows are then SEEN texts: their "
                    "score only shows a broken run and must not be reported as validation")
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=200,
                    help="steps between backup copies of the weights in <out>/partial; 0 = off")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dist-weight", type=float, default=0.0,
                    help="weight of the distance loss; 0 = classification only")
    ap.add_argument("--dist-key", default="new_info", choices=["new_info", "ncd", "ngram"])
    ap.add_argument("--dist-file", default=ROOT / "data" / "processed" / "distance.jsonl")
    ap.add_argument("--strip-markdown", action="store_true",
                    help="remove * # ` marks, which in training occur only in label 2")
    ap.add_argument("--aug", nargs="*", help="translated groups (not used, script not included), "
                    "train only")
    ap.add_argument("--aug-groups", type=int, default=0, help="per --aug file, 0 = all")
    # Speed options. Defaults reproduce the original behaviour exactly.
    ap.add_argument("--no-attn-mask", action="store_true",
                    help="no padding mask in the backbone (equivalent: causal + right padding)")
    ap.add_argument("--ckpt-layers", type=int, default=-1,
                    help="gradient-checkpoint only the first N layers; -1 all, 0 none")
    ap.add_argument("--bf16-frozen", action="store_true",
                    help="keep frozen embeddings/norms in bf16 instead of fp32")
    ap.add_argument("--single-quant", action="store_true", help="4-bit without double quant")
    ap.add_argument("--no-quant", action="store_true", help="bf16 weights, no 4-bit")
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-modules", nargs="*", help="default: every linear layer")
    ap.add_argument("--n-layers", type=int, default=0,
                    help="use only the first N decoder layers, 0 = all (changes the model)")
    ap.add_argument("--compile", action="store_true", help="torch.compile each decoder layer")
    ap.add_argument("--tiny", action="store_true", help="random 2-layer model on CPU")
    args = ap.parse_args()
    if not args.tiny and not args.model:
        ap.error("--model is required unless --tiny")
    if args.train_all and (args.holdout_lang or args.aug):
        ap.error("--train-all works only in fold mode, without --aug")

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if not args.out:
        ap.error("--out is required outside the runner")
    device = "cpu" if args.tiny else "cuda"
    if not args.tiny and os.environ.get("AIGC_MAX_GPU_GB"):   # hard cap set by the runner
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, float(os.environ["AIGC_MAX_GPU_GB"]) / total))
    amp = not args.tiny

    groups = {}
    for line in open(args.data, encoding="utf-8"):
        r = json.loads(line)
        if args.strip_markdown:
            r["text"] = re.sub(r"[*#`]+", "", r["text"])
        groups.setdefault(r["lang"], {}).setdefault(r["group_id"], []).append(r)
    train, val = [], []
    for lang in sorted(groups):
        gs = list(groups[lang].values())
        rng.shuffle(gs)
        if args.holdout_lang:
            tr = [] if lang == args.holdout_lang else gs
            va = gs if lang == args.holdout_lang else []
        else:
            tr = [g for g in gs if args.train_all or g[0]["fold"] != args.fold]
            va = [g for g in gs if g[0]["fold"] == args.fold]
        if args.groups_per_lang:
            tr = tr[:args.groups_per_lang]
        train += [r for g in tr for r in g]
        val += [r for g in va[:args.val_groups] for r in g]
    assert train and val, "empty split: check --holdout-lang / --fold"
    # --aug (not used in the submission): translated training groups,
    # added to TRAIN only. A translation of a validation group would leak its content, so
    # rows whose source group is in the validation fold (fold mode) or in the held-out
    # language (holdout mode) are refused.
    for path in args.aug or []:
        ag = {}
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if args.strip_markdown:
                r["text"] = re.sub(r"[*#`]+", "", r["text"])
            ag.setdefault(r["group_id"], []).append(r)
        ag = [g for g in ag.values() if len(g) == 3]
        if args.holdout_lang:
            assert all(g[0]["src_lang"] != args.holdout_lang for g in ag), path
        else:
            ag = [g for g in ag if g[0]["fold"] != args.fold]
        rng.shuffle(ag)
        if args.aug_groups:
            ag = ag[:args.aug_groups]
        train += [r for g in ag for r in g]
        print(f"aug {path}: {len(ag)} groups", flush=True)
    if args.train_all:
        print("WARNING: --train-all: the validation texts are also training texts", flush=True)
    else:
        assert not {r["group_id"] for r in train} & {r["group_id"] for r in val}
    assert not {r.get("src_group") for r in train} & {r["group_id"] for r in val}
    print(f"train {len(train)} texts, val {len(val)} texts", flush=True)

    target = None
    if args.dist_weight:
        D = {}
        for line in open(args.dist_file):
            r = json.loads(line)
            D[r["group_id"], r["label"]] = r[args.dist_key]
        # translated rows take the distance of their source pair (approximation)
        target = torch.tensor([D[r.get("src_group", r["group_id"]), r["label"]]
                               for r in train]).float()

    tok, model = build(args, device)
    pad = 0 if tok is None else tok.pad_token_id
    tr_ids = encode(tok, [r["text"] for r in train], args.max_len)
    va_ids = encode(tok, [r["text"] for r in val], args.max_len)
    y = torch.tensor([r["label"] for r in train])

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total = max(1, math.ceil(len(train) / args.batch / args.accum * args.epochs))
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))

    t0, step, micro, run = time.time(), 0, 0, 0.0
    model.train()
    while step < total:
        for idx in batches(tr_ids, args.batch, True, rng):
            x, m = collate(tr_ids, idx, pad, device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                logits, d = model(x, m)
            loss = nn.functional.cross_entropy(logits.float(), y[idx].to(device))
            if target is not None:
                loss = loss + args.dist_weight * nn.functional.smooth_l1_loss(
                    d.float(), target[idx].to(device), beta=0.1)
            (loss / args.accum).backward()
            run += loss.item(); micro += 1
            if micro % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0 or step == total:
                    el = time.time() - t0
                    print(f"step {step}/{total} loss {run / micro:.4f} "
                          f"{el / step:.2f}s/step eta {(total - step) * el / step / 60:.0f}m",
                          flush=True)
                    run, micro = 0.0, 0
                if args.save_every and step % args.save_every == 0 and step < total:
                    save_weights(model, Path(args.out) / "partial")
                if step >= total:
                    break

    save_weights(model, Path(args.out))     # before validation: a late crash keeps the run
    prob, dist = predict(model, va_ids, args.batch * 2, pad, device, amp)
    res = report(val, prob)
    if target is not None:           # within one class, so class identity cannot inflate it
        from scipy.stats import spearmanr
        sel = [i for i, r in enumerate(val) if r["label"] == 2]
        rho = spearmanr(dist[sel], [D[val[i]["group_id"], 2] for i in sel])[0]
        res["all"]["distance_spearman_refined"] = round(float(rho), 4)
        print("distance spearman within refined", round(float(rho), 4))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "val_prob.npy", prob)
    np.save(out / "val_dist.npy", dist)
    json.dump([[r["group_id"], r["label"]] for r in val], open(out / "val_ids.json", "w"))
    json.dump({"args": {k: str(v) for k, v in vars(args).items()}, "results": res,
               "train_minutes": round((time.time() - t0) / 60, 1)},
              open(out / "metrics.json", "w"), indent=1)
    for k, v in res.items():
        print(k, v["macro_f1"], v["f1_hwt_lgt_hlt"], "n", v["n"])


if __name__ == "__main__":
    main()
