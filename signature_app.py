#!/usr/bin/env python3
"""
Lightweight handwritten-signature recognition demo.

Dataset layout (one folder per person, any image format Pillow can read):

    data/
      alice/  sig1.png sig2.png ...
      bob/    sig1.png ...
      carol/  ...

Commands:
    python signature_app.py demo                      # synthetic data, no files needed
    python signature_app.py train --data data         # train + test + write CSV
    python signature_app.py predict sig.png           # is this a known person?

How "known vs. unknown" works:
    Each signature is compared with the training signatures (PCA + nearest
    neighbour). If the best match's confidence is below --threshold, the signature is
    reported as "unknown". During `train`, --holdout N people are kept out of
    training entirely and used as impostors, so the report shows how well
    unknown signatures are rejected.

Requires: numpy, pandas, scikit-learn, Pillow, joblib (all standard).
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}
CANVAS = (96, 48)  # width, height of normalized signature image
UNKNOWN = "unknown"


# ----------------------------------------------------------------- features
def preprocess(img: Image.Image) -> np.ndarray:
    """Grayscale -> ink mask -> crop to ink -> fit into a fixed canvas -> flat vector."""
    g = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    # Ink is the minority colour: if the image is mostly dark, invert it.
    if g.mean() < 0.5:
        g = 1.0 - g
    ink = 1.0 - g  # 1 = ink, 0 = paper
    # Otsu-like simple threshold to drop paper noise
    ink[ink < max(0.15, ink.mean() + 0.5 * ink.std() * 0.0 + 0.1)] = 0.0
    ys, xs = np.where(ink > 0)
    if len(xs) == 0:
        return np.zeros(CANVAS[0] * CANVAS[1], dtype=np.float32)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Resize keeping aspect ratio, then centre on a blank canvas
    h, w = ink.shape
    scale = min(CANVAS[0] / w, CANVAS[1] / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    small = Image.fromarray((ink * 255).astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    canvas = np.zeros((CANVAS[1], CANVAS[0]), dtype=np.float32)
    ox, oy = (CANVAS[0] - new_w) // 2, (CANVAS[1] - new_h) // 2
    canvas[oy:oy + new_h, ox:ox + new_w] = np.asarray(small, dtype=np.float32) / 255.0

    # Blur slightly so small pen-position shifts matter less
    blur = Image.fromarray((canvas * 255).astype(np.uint8)).resize(
        (CANVAS[0] // 2, CANVAS[1] // 2), Image.BOX
    )
    pix = np.asarray(blur, dtype=np.float32).ravel() / 255.0

    # Add aspect ratio as a cheap extra feature (signatures differ in shape)
    return np.append(pix, [w / h]).astype(np.float32)


def load_dataset(root: Path):
    X, y, paths = [], [], []
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(person_dir.iterdir()):
            if f.suffix.lower() in IMG_EXTS:
                try:
                    X.append(preprocess(Image.open(f)))
                    y.append(person_dir.name)
                    paths.append(str(f))
                except Exception as e:  # skip unreadable files
                    print(f"  skipped {f}: {e}", file=sys.stderr)
    if not X:
        sys.exit(f"No images found under {root}/<person>/")
    return np.array(X), np.array(y), np.array(paths)


# ------------------------------------------------------------------- model
class SignatureModel:
    """PCA + nearest-neighbour matcher with a distance-based 'unknown' check.

    A signature is compared with every training signature in PCA space. The
    closest one names the candidate person. How close is "close enough" is
    learned from the training data itself: the typical distance between two
    genuine signatures of the same person (95th percentile, leave-one-out).
    score = distance / typical_distance  (<=1 means "as close as genuine pairs")
    confidence = exp(-score^2 / 2)  (1.0 = identical, falls toward 0 as score grows)
    """

    def __init__(self, n_components=30):
        self.n_components = n_components

    def fit(self, X, y):
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.pca_ = PCA(n_components=max(2, min(self.n_components, len(X) - 1)),
                        random_state=0).fit(Z)
        self.Z_, self.y_ = self.pca_.transform(Z), np.asarray(y)
        self.classes_ = np.unique(self.y_)
        # leave-one-out nearest same-person distance for every training sample
        d = np.linalg.norm(self.Z_[:, None] - self.Z_[None], axis=2)
        np.fill_diagonal(d, np.inf)
        same = self.y_[:, None] == self.y_[None]
        loo = np.where(same, d, np.inf).min(axis=1)
        loo = loo[np.isfinite(loo)]
        self.ref_ = float(np.percentile(loo, 95)) if len(loo) else 1.0
        return self

    def score(self, X):
        Z = self.pca_.transform(self.scaler_.transform(X))
        d = np.linalg.norm(Z[:, None] - self.Z_[None], axis=2)
        nn = d.argmin(axis=1)
        return self.y_[nn], d[np.arange(len(Z)), nn] / self.ref_


def build_model(n_samples: int):
    return SignatureModel()


def decide(model, X, threshold):
    names, score = model.score(X)
    conf = np.exp(-(score ** 2) / 2)
    final = np.where(conf >= threshold, names, UNKNOWN)
    return names, conf, final


# --------------------------------------------------------------- train/test
def run_train(args):
    X, y, paths = load_dataset(Path(args.data))
    people = sorted(set(y))
    print(f"Loaded {len(y)} signatures from {len(people)} people: {', '.join(people)}")

    holdout = args.holdout if args.holdout is not None else (1 if len(people) >= 4 else 0)
    rng = np.random.RandomState(args.seed)
    unknown_people = list(rng.choice(people, holdout, replace=False)) if holdout else []
    known_mask = ~np.isin(y, unknown_people)
    if unknown_people:
        print(f"Held-out (treated as unknown impostors): {', '.join(unknown_people)}")

    Xk, yk, pk = X[known_mask], y[known_mask], paths[known_mask]
    Xtr, Xte, ytr, yte, _, pte = train_test_split(
        Xk, yk, pk, test_size=args.test_size, stratify=yk, random_state=args.seed
    )
    model = build_model(len(ytr)).fit(Xtr, ytr)

    # Test set = unseen samples of known people + all samples of held-out people
    Xte_all = np.vstack([Xte, X[~known_mask]]) if unknown_people else Xte
    true_all = np.concatenate([yte, np.full((~known_mask).sum(), UNKNOWN)]) if unknown_people else yte
    paths_all = np.concatenate([pte, paths[~known_mask]]) if unknown_people else pte

    best_guess, conf, final = decide(model, Xte_all, args.threshold)
    df = pd.DataFrame({
        "image": paths_all,
        "true_label": true_all,
        "best_guess": best_guess,
        "confidence": conf.round(4),
        "prediction": final,
        "correct": final == true_all,
    })
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    is_known = true_all != UNKNOWN
    acc = df["correct"].mean()
    print("\n=== Results ===")
    print(f"Train samples : {len(ytr)}   Test samples: {len(df)}")
    print(f"Overall accuracy            : {acc:.1%}")
    print(f"Known people  (correct ID)  : {df.loc[is_known, 'correct'].mean():.1%}   "
          f"[false rejects: {(df.loc[is_known, 'prediction'] == UNKNOWN).mean():.1%}]")
    if unknown_people:
        print(f"Unknown people (rejected)   : {df.loc[~is_known, 'correct'].mean():.1%}   "
              f"[false accepts: {(df.loc[~is_known, 'prediction'] != UNKNOWN).mean():.1%}]")
    print(f"Threshold                   : {args.threshold}")
    print(f"Results CSV  -> {out}")

    joblib.dump({"model": model, "threshold": args.threshold}, args.model)
    print(f"Model        -> {args.model}")


def run_predict(args):
    bundle = joblib.load(args.model)
    model, thr = bundle["model"], args.threshold or bundle["threshold"]
    rows = []
    for f in args.images:
        X = preprocess(Image.open(f))[None, :]
        guess, conf, final = decide(model, X, thr)
        verdict = f"MATCH: {final[0]}" if final[0] != UNKNOWN else "NO MATCH (unknown person)"
        print(f"{f}: {verdict}  (best guess: {guess[0]}, confidence {conf[0]:.1%})")
        rows.append({"image": f, "best_guess": guess[0], "confidence": round(float(conf[0]), 4),
                     "prediction": final[0]})
    if args.output:
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f"Saved -> {args.output}")


# ---------------------------------------------------------- synthetic demo
def _person_template(rng, n_pts=14):
    """A person's 'signature style': a random wavy polyline with a trailing flourish."""
    xs = np.linspace(0.05, 0.95, n_pts) + rng.normal(0, 0.015, n_pts)
    ys = 0.5 + rng.normal(0, 0.22, n_pts)
    return np.stack([xs, ys], axis=1)


def _render(template, rng, size=(300, 120)):
    w, h = size
    pts = template + rng.normal(0, 0.012, template.shape)           # hand variation
    ang = rng.normal(0, 0.05)                                       # slight rotation
    c, s = np.cos(ang), np.sin(ang)
    pts = (pts - 0.5) @ np.array([[c, -s], [s, c]]) * rng.uniform(0.9, 1.1) + 0.5
    # smooth the polyline with linear interpolation + a bit of subpixel jitter
    t = np.linspace(0, len(pts) - 1, 160)
    xs = np.interp(t, np.arange(len(pts)), pts[:, 0]) * w * 0.85 + w * 0.075
    ys = np.interp(t, np.arange(len(pts)), pts[:, 1]) * h * 0.85 + h * 0.075
    img = Image.new("L", size, 255)
    d = ImageDraw.Draw(img)
    width = int(rng.integers(2, 4))
    d.line(list(zip(xs, ys)), fill=int(rng.integers(0, 60)), width=width, joint="curve")
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 6, (h, w))  # scan noise
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_synthetic(root: Path, people=6, per_person=20, seed=0):
    rng = np.random.default_rng(seed)
    names = ["alice", "bob", "carol", "dave", "erin", "frank", "grace", "heidi"][:people]
    # Pick signature styles that are clearly different from each other
    templates = []
    while len(templates) < len(names):
        cand = _person_template(rng)
        if all(np.abs(cand[:, 1] - t[:, 1]).mean() > 0.17 for t in templates):
            templates.append(cand)
    for name, tpl in zip(names, templates):
        (root / name).mkdir(parents=True, exist_ok=True)
        for i in range(per_person):
            _render(tpl, rng).save(root / name / f"sig_{i:02d}.png")
    print(f"Generated synthetic signatures for {len(names)} people in {root}/")


def run_demo(args):
    root = Path("synthetic_data")
    make_synthetic(root, people=args.people, per_person=args.per_person, seed=args.seed)
    args.data, args.test_size, args.holdout = str(root), 0.3, None
    run_train(args)


# --------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description="Handwritten signature recognition demo")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--threshold", type=float, default=0.45,
                        help="min confidence to accept a match (default 0.45)")
        sp.add_argument("--model", default="signature_model.joblib")
        sp.add_argument("--seed", type=int, default=42)

    t = sub.add_parser("train", help="train on data/<person>/*.png, test, write CSV")
    t.add_argument("--data", default="data")
    t.add_argument("--output", default="results/signature_results.csv")
    t.add_argument("--test-size", type=float, default=0.3)
    t.add_argument("--holdout", type=int, default=None,
                   help="people held out as unknown impostors (default: 1 if >=4 people)")
    common(t)
    t.set_defaults(func=run_train)

    d = sub.add_parser("demo", help="generate synthetic signatures, then train + test")
    d.add_argument("--people", type=int, default=6)
    d.add_argument("--per-person", type=int, default=20)
    d.add_argument("--output", default="results/signature_results.csv")
    common(d)
    d.set_defaults(func=run_demo)

    r = sub.add_parser("predict", help="classify one or more signature images")
    r.add_argument("images", nargs="+")
    r.add_argument("--output", default=None, help="optional CSV for predictions")
    r.add_argument("--model", default="signature_model.joblib")
    r.add_argument("--threshold", type=float, default=None)
    r.set_defaults(func=run_predict)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
