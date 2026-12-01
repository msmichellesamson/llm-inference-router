"""Experiment: Does the learned router generalize beyond MT-Bench?

Question: The MiniLM+LogReg complexity classifier from exp 02 hit AUC 0.94
on MT-Bench. That is suspicious on 80 category-balanced prompts. Does it
hold up on real user chat from LMSYS Chatbot Arena, or did we just learn
MT-Bench's category structure?

Method: train on MT-Bench, eval on Arena proxy labels (strong-model wins
= hard, weak-model wins/ties = easy), and the reverse. Report AUC both
directions plus AUC by prompt-length quartile.

Output lives under experiments/03_lmsys_arena_generalization/:
  - results.json    headline metrics
  - cross_eval.png  AUC bar chart + length-bucket breakdown
  - findings.md     written up separately
"""

import json
import os
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

SLUG = "03_lmsys_arena_generalization"
OUT_DIR = Path("experiments") / SLUG
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Model tiers for the Arena proxy label.
# Idea (RouteLLM-style): if the GPT-4-class model won the pairwise vote on
# this prompt, the prompt is "hard" (needed the strong model). If a small
# model won or it tied, it's "easy".
STRONG_MODELS = {
    "gpt-4", "gpt-4-0314", "gpt-4-0613", "gpt-4-turbo",
    "claude-1", "claude-2", "claude-2.0", "claude-2.1",
    "claude-instant-1",  # borderline but generally stronger than the small OSS ones
    "palm-2", "gemini-pro",
}
WEAK_MODELS = {
    "vicuna-7b", "vicuna-13b", "vicuna-33b",
    "koala-13b", "alpaca-13b", "fastchat-t5-3b",
    "llama-13b", "llama-2-7b-chat", "llama-2-13b-chat",
    "mpt-7b-chat", "mpt-30b-chat",
    "oasst-pythia-12b", "RWKV-4-Raven-14B", "chatglm-6b",
    "dolly-v2-12b", "stablelm-tuned-alpha-7b",
    "guanaco-33b", "wizardlm-13b",
}


def tier(model_name: str) -> str:
    if not model_name:
        return "unknown"
    m = model_name.lower()
    if m in STRONG_MODELS:
        return "strong"
    if m in WEAK_MODELS:
        return "weak"
    # Heuristic fallback for the long tail.
    if "gpt-4" in m or "claude" in m:
        return "strong"
    if any(k in m for k in ["7b", "13b", "3b", "pythia", "dolly", "vicuna", "koala", "alpaca", "mpt", "chatglm", "rwkv", "stable"]):
        return "weak"
    return "unknown"


def is_mostly_english(text: str) -> bool:
    if not text:
        return False
    # Cheap ASCII ratio check. Not perfect but fine for filtering.
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    return ascii_chars / max(len(text), 1) > 0.9


def load_mtbench_prompts():
    """MT-Bench prompts with a complexity label.

    We reuse the same labeling scheme as exp 02: 'writing', 'roleplay',
    'extraction' => easy (0); 'reasoning', 'math', 'coding', 'stem',
    'humanities' => hard (1). This keeps the training signal consistent
    with what the router actually learned previously.
    """
    from datasets import load_dataset

    print("[data] loading MT-Bench (HuggingFaceH4/mt_bench_prompts)...")
    ds = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
    easy_cats = {"writing", "roleplay", "extraction"}
    hard_cats = {"reasoning", "math", "coding", "stem", "humanities"}

    prompts, labels = [], []
    for row in ds:
        turns = row.get("prompt") or row.get("turns") or []
        if isinstance(turns, list) and turns:
            first = turns[0]
        else:
            first = row.get("prompt_1") or ""
        cat = (row.get("category") or "").lower()
        if cat in easy_cats:
            labels.append(0)
        elif cat in hard_cats:
            labels.append(1)
        else:
            continue
        prompts.append(first)
    print(f"[data] MT-Bench: {len(prompts)} labeled prompts "
          f"(hard={sum(labels)}, easy={len(labels)-sum(labels)})")
    return prompts, np.array(labels)


def load_arena_prompts(target_n: int = 1000):
    """Stream lmsys-chat-1m, take English single-turn first messages with a
    clear pairwise winner between a strong and a weak model.

    Label: 1 if strong model won, 0 if weak model won or tie.
    """
    from datasets import load_dataset

    print("[data] streaming lmsys/lmsys-chat-1m...")
    try:
        ds = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True)
    except Exception as e:
        # Some environments require auth. Fall back to a smaller public mirror.
        print(f"[data] primary load failed ({e}); trying lmsys-arena-human-preference-55k...")
        ds = load_dataset("lmsys/lmsys-arena-human-preference-55k", split="train", streaming=True)

    prompts, labels, lengths = [], [], []
    seen = set()
    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > 200_000:
            break

        # Schemas differ between the two datasets; handle both.
        conv_a = row.get("conversation_a") or row.get("conversation") or []
        model_a = row.get("model_a") or row.get("model") or ""
        model_b = row.get("model_b") or ""
        winner = row.get("winner") or row.get("winner_model") or ""
        lang = row.get("language") or "English"

        # Extract first user turn.
        first_user = None
        if isinstance(conv_a, list):
            for turn in conv_a:
                if isinstance(turn, dict) and turn.get("role") == "user":
                    first_user = turn.get("content")
                    break
        if first_user is None:
            # 55k schema stores prompt directly sometimes
            first_user = row.get("prompt")
            if isinstance(first_user, list) and first_user:
                first_user = first_user[0]

        if not first_user or not isinstance(first_user, str):
            continue
        if lang and lang.lower() != "english":
            continue
        if not is_mostly_english(first_user):
            continue

        prompt_norm = re.sub(r"\s+", " ", first_user).strip().lower()[:200]
        if prompt_norm in seen:
            continue
        seen.add(prompt_norm)

        ta, tb = tier(model_a), tier(model_b)
        if {ta, tb} != {"strong", "weak"}:
            continue

        # Determine label.
        w = (winner or "").lower()
        if w in ("tie", "tie (bothbad)", "tie (both bad)"):
            label = 0  # tie -> weak model was good enough -> easy
        elif w in ("model_a", "a"):
            label = 1 if ta == "strong" else 0
        elif w in ("model_b", "b"):
            label = 1 if tb == "strong" else 0
        else:
            continue

        prompts.append(first_user)
        labels.append(label)
        lengths.append(len(first_user))

        if len(prompts) >= target_n:
            break

    print(f"[data] Arena: scanned {scanned}, kept {len(prompts)} prompts "
          f"(hard={sum(labels)}, easy={len(labels)-sum(labels)})")
    return prompts, np.array(labels), np.array(lengths)


def embed(prompts, model):
    print(f"[embed] encoding {len(prompts)} prompts...")
    return model.encode(prompts, batch_size=64, show_progress_bar=False,
                        convert_to_numpy=True, normalize_embeddings=True)


def train_eval(X_train, y_train, X_test, y_test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED,
                             class_weight="balanced")
    clf.fit(X_train, y_train)
    scores = clf.predict_proba(X_test)[:, 1]
    try:
        auc = float(roc_auc_score(y_test, scores))
    except ValueError:
        auc = float("nan")
    return clf, scores, auc


def auc_by_length_quartile(scores, labels, lengths):
    from sklearn.metrics import roc_auc_score

    qs = np.quantile(lengths, [0.25, 0.5, 0.75])
    buckets = np.digitize(lengths, qs)  # 0..3
    out = {}
    for b in range(4):
        mask = buckets == b
        if mask.sum() < 10:
            out[f"q{b}"] = {"n": int(mask.sum()), "auc": None,
                            "len_range": [float(lengths[mask].min()) if mask.any() else None,
                                          float(lengths[mask].max()) if mask.any() else None]}
            continue
        y = labels[mask]
        s = scores[mask]
        if len(set(y)) < 2:
            out[f"q{b}"] = {"n": int(mask.sum()), "auc": None,
                            "len_range": [int(lengths[mask].min()), int(lengths[mask].max())],
                            "note": "single-class bucket"}
            continue
        out[f"q{b}"] = {
            "n": int(mask.sum()),
            "auc": float(roc_auc_score(y, s)),
            "len_range": [int(lengths[mask].min()), int(lengths[mask].max())],
            "pos_rate": float(y.mean()),
        }
    return out


def make_plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: cross-domain AUC bars
    ax = axes[0]
    names = ["MT-Bench -> MT-Bench\n(in-domain)",
             "MT-Bench -> Arena\n(transfer)",
             "Arena -> Arena\n(in-domain)",
             "Arena -> MT-Bench\n(transfer)"]
    vals = [results["in_domain_mtbench_auc"],
            results["train_mtbench_eval_arena_auc"],
            results["in_domain_arena_auc"],
            results["train_arena_eval_mtbench_auc"]]
    colors = ["#4c72b0", "#dd8452", "#4c72b0", "#dd8452"]
    bars = ax.bar(names, vals, color=colors)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="random")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("ROC AUC")
    ax.set_title("Cross-domain generalization")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                ha="center", fontsize=9)
    ax.legend(loc="lower right")

    # Right: AUC by length quartile (MT-Bench -> Arena only)
    ax = axes[1]
    buckets = results["arena_auc_by_length_quartile"]
    xs, ys, ns = [], [], []
    for k in ["q0", "q1", "q2", "q3"]:
        b = buckets.get(k, {})
        lr = b.get("len_range") or [0, 0]
        label = f"Q{k[-1]}\n[{lr[0]},{lr[1]}]" if lr[0] is not None else f"Q{k[-1]}"
        xs.append(label)
        ys.append(b.get("auc") if b.get("auc") is not None else 0)
        ns.append(b.get("n", 0))
    bars = ax.bar(xs, ys, color="#55a868")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("ROC AUC (Arena, trained on MT-Bench)")
    ax.set_title("Transfer AUC by prompt-length quartile")
    for b, v, n in zip(bars, ys, ns):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02,
                f"{v:.2f}\nn={n}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def main():
    print(f"[init] seed={SEED}, output dir={OUT_DIR}")

    # step 1/4
    print("[step 1/4] loading datasets")
    mt_prompts, mt_labels = load_mtbench_prompts()
    arena_prompts, arena_labels, arena_lengths = load_arena_prompts(target_n=1000)

    if len(mt_prompts) < 20 or len(arena_prompts) < 100:
        raise RuntimeError(
            f"insufficient data: mtbench={len(mt_prompts)}, arena={len(arena_prompts)}"
        )

    mt_lengths = np.array([len(p) for p in mt_prompts])

    # step 2/4
    print("[step 2/4] loading MiniLM encoder")
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    X_mt = embed(mt_prompts, encoder)
    X_ar = embed(arena_prompts, encoder)

    # step 3/4
    print("[step 3/4] training + cross-evaluating")
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_score

    # In-domain baselines via 5-fold CV (keeps it honest).
    cv_mt = cross_val_score(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        X_mt, mt_labels, cv=min(5, max(2, len(mt_labels) // 10)),
        scoring="roc_auc",
    )
    in_mt_auc = float(cv_mt.mean())
    print(f"       in-domain MT-Bench AUC (CV): {in_mt_auc:.3f}")

    cv_ar = cross_val_score(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        X_ar, arena_labels, cv=5, scoring="roc_auc",
    )
    in_ar_auc = float(cv_ar.mean())
    print(f"       in-domain Arena AUC (CV):    {in_ar_auc:.3f}")

    # Transfer: train MT-Bench -> eval Arena
    _, ar_scores, mt2ar_auc = train_eval(X_mt, mt_labels, X_ar, arena_labels)
    print(f"       MT-Bench -> Arena AUC:       {mt2ar_auc:.3f}")

    # Transfer: train Arena -> eval MT-Bench
    _, mt_scores, ar2mt_auc = train_eval(X_ar, arena_labels, X_mt, mt_labels)
    print(f"       Arena -> MT-Bench AUC:       {ar2mt_auc:.3f}")

    # Length quartile breakdown on the primary transfer direction (MT -> Arena)
    len_buckets = auc_by_length_quartile(ar_scores, arena_labels, arena_lengths)

    # Trivial baseline: "always predict majority class" sanity check
    arena_pos_rate = float(arena_labels.mean())
    mt_pos_rate = float(mt_labels.mean())

    # step 4/4
    print("[step 4/4] saving artifacts")
    results = {
        "seed": SEED,
        "n_mtbench": int(len(mt_prompts)),
        "n_arena": int(len(arena_prompts)),
        "mtbench_hard_rate": mt_pos_rate,
        "arena_hard_rate": arena_pos_rate,
        "in_domain_mtbench_auc": in_mt_auc,
        "in_domain_arena_auc": in_ar_auc,
        "train_mtbench_eval_arena_auc": mt2ar_auc,
        "train_arena_eval_mtbench_auc": ar2mt_auc,
        "arena_auc_by_length_quartile": len_buckets,
        "notes": {
            "arena_label_proxy": "strong-model win => hard(1); weak win or tie => easy(0)",
            "strong_models": sorted(STRONG_MODELS),
            "weak_models": sorted(WEAK_MODELS),
            "mtbench_label_scheme": "writing/roleplay/extraction=easy; "
                                    "reasoning/math/coding/stem/humanities=hard",
        },
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    make_plot(results, OUT_DIR / "cross_eval.png")
    print(f"[done] wrote {OUT_DIR/'results.json'} and {OUT_DIR/'cross_eval.png'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)