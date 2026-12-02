# nephoscan

Two checks for code you are about to ship.

1. **`nephoscan risk`**: rank commits by how likely they are to introduce a vulnerability, so reviewers read the
   riskiest first. Calibrated ML model with abstention ("high / uncertain / low").
2. **`nephoscan public-env`**: find secrets exposed through client-side env prefixes (`NEXT_PUBLIC_`, `VITE_`,
   `PUBLIC_`, ...). Those variables are inlined into the browser bundle, so a secret set that way leaks without
   ever being hardcoded.

This repository is the CS4431 (Machine Learning for Cyber Security) semester-end project. The full report is in
[`report/CS4431_Project_Report.tex`](report/CS4431_Project_Report.tex) and the methodology / results narrative is
also in [`docs/REPORT.md`](docs/REPORT.md).

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                 # creates the `nephoscan` CLI
pip install matplotlib           # only needed to render plots
```

The dependency pins used for the reported runs are in [`requirements.txt`](requirements.txt).

## Reproduce the headline numbers in the report

The project ships a deterministic synthetic corpus with the same schema as the real OSV corpus, so the full
training + evaluation pipeline runs end-to-end in under thirty seconds with no network access:

```bash
# 1. deterministic demo corpus (no network)
nephoscan risk data synthetic --out corpus-demo.jsonl --repos 10 --per-repo 80 --seed 0

# 2. train 7 ML algorithms (LR, GBM, RF, Linear SVM, k-NN, MLP, LR+GBM ensemble) + 3 baselines
#    full classical metric suite (ROC-AUC, PR-AUC, accuracy, precision, recall, F1, confusion matrix)
nephoscan risk compare corpus-demo.jsonl --out results --seed 0
```

Outputs:
- `results/comparison.json` — every metric for every model, plus the ROC/PR curves and confusion matrices.
- `results/roc_curves.png`, `pr_curves.png`, `metric_bars.png`, `confusion_matrices.png`, `feature_importance.png`.

Tests: `python -m pytest tests/` (39 tests, < 2 s).

## Model comparison (held-out repositories)

Repository-disjoint split, 528 train / 138 test commits, 1:5 matched design (chance PR-AUC 0.167).
Ranked by PR-AUC:

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.974** | **0.924** | **0.964** | **0.875** | **0.913** | **0.894** |
| LR + GBM ensemble | 0.966 | 0.893 | 0.957 | 0.840 | 0.913 | 0.875 |
| Linear SVM | 0.945 | 0.864 | 0.957 | 0.870 | 0.870 | 0.870 |
| k-Nearest Neighbours | 0.928 | 0.862 | 0.957 | 1.000 | 0.739 | 0.850 |
| HistGradientBoosting | 0.952 | 0.856 | 0.928 | 0.760 | 0.826 | 0.792 |
| Random Forest | 0.941 | 0.840 | 0.942 | 0.857 | 0.783 | 0.818 |
| MLP | 0.893 | 0.837 | 0.942 | 0.857 | 0.783 | 0.818 |
| baseline: keyword | 0.849 | 0.670 | 0.906 | 0.857 | 0.522 | 0.649 |
| baseline: churn | 0.681 | 0.465 | 0.746 | 0.350 | 0.609 | 0.444 |
| baseline: age (no code) | 0.562 | 0.203 | 0.507 | 0.215 | 0.739 | 0.333 |

Best learned model beats the strongest baseline by **+0.125 ROC-AUC** and **+0.245 F1**. The age baseline sits
near the chance PR-AUC of 0.167, confirming the time-matched negative-sampling design removed the age confound.

### Real OSV corpus (reproducibility, network required)

```bash
nephoscan risk data build -e PyPI -o corpus.jsonl --max-repos 45   # OSV advisories + SZZ blame + bare clones
nephoscan risk compare corpus.jsonl --out results-real --seed 0
```

Prior results on 28 held-out repositories, 3 seeds, PR-AUC with 95 % CIs over repositories (chance 0.167):

| Scorer | PR-AUC |
|---|---|
| age (no code) | 0.20 [0.19, 0.23] |
| keyword | 0.38 [0.34, 0.42] |
| churn | 0.43 [0.39, 0.46] |
| model (LR+GBM ensemble, calibrated) | 0.51 [0.47, 0.55] |

The lower absolute numbers reflect the weak OSV labelling and heavier within-repo noise; the ordering of the
scorers is the same.

## Production workflow (ranking + abstention)

```bash
nephoscan public-env .                          # scan env files, configs, client code
nephoscan public-env . --bundle .next --fail    # also search the built output; exit 1 on MEDIUM or worse

nephoscan risk data build -e PyPI -o corpus.jsonl --max-repos 45   # label commits from OSV advisories
nephoscan risk train corpus.jsonl                                  # train, calibrate conformally, evaluate
nephoscan risk score origin/main..HEAD                             # rank a branch
nephoscan risk card                                                # how it was trained, how well it did
```

## Docker

```bash
docker run --rm -v "$PWD:/work:ro" ghcr.io/ani07-05/nephoscan public-env . --bundle .next --fail
docker run --rm -v "$PWD:/repo:ro" -v ~/.cache/nephoscan/risk-model:/home/scanner/model:ro \
  ghcr.io/ani07-05/nephoscan risk score origin/main..HEAD --repo /repo --model /home/scanner/model
```

`risk score` needs a trained model (see above); `public-env` needs nothing else.

## Architecture

![Nephoscan system architecture](report/figures/architecture.png)

## Documentation

- **Semester-end project report** (LaTeX, template-compliant): [`report/CS4431_Project_Report.tex`](report/CS4431_Project_Report.tex)
- **Methodology narrative**: [`docs/REPORT.md`](docs/REPORT.md)
- **Change-risk training details**: [`docs/RISK.md`](docs/RISK.md)

Labels come from SZZ blame on advisory fix commits and have **not been audited yet** for the real OSV corpus.
Treat the real-corpus numbers as "predicts SZZ-labeled introducing commits"; the demo-corpus numbers reported
above are the ground-truth labels of the synthetic generator and so are precision-free.

## License

MIT. See [LICENSE](LICENSE).
