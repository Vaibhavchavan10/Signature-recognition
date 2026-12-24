# Signature recognition demo

Tells whether a handwritten signature belongs to a known person or not.
Pipeline: crop to ink -> resize to fixed canvas -> PCA -> nearest-neighbour match
with a learned distance cut-off for "unknown".

## Install
    pip install -r requirements.txt

## Try it without any data
    python signature_app.py demo
Generates synthetic signatures, trains, tests, prints accuracy and writes
`results/signature_results.csv`.

## Use your own signatures
Put images in one folder per person:

    data/alice/*.png
    data/bob/*.png
    ...

    python signature_app.py train --data data
    python signature_app.py predict some_signature.png
    python signature_app.py predict a.png b.png --output predictions.csv

Useful options: `--threshold 0.45` (higher = stricter, more "unknown"),
`--holdout N` (people kept out of training to act as impostors),
`--test-size 0.3`, `--output path.csv`.

## Output CSV columns
image, true_label, best_guess, confidence, prediction, correct
(`prediction` is `unknown` when confidence < threshold.)

## Notes
- Needs a few samples per person (aim for 10+). More people with similar
  signatures = lower accuracy.
- This is a demo, not a security system: no forgery detection or liveness check.
