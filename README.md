# Fraud detection pipeline ordering

*A Pipeline Ordering Framework for Hybrid Data Augmentation and Cleaning in Fraud Detection Under Extreme Class Imbalance*

**Basant N. Radwan, Ehab E. Hassanein and Noha N. Mohy**

This repository contains the code and archived results for a study of how the order of data augmentation and cleaning affects fraud detection. The pipelines combine the synthetic minority oversampling technique (SMOTE), generative adversarial networks (GANs), edited nearest neighbors (ENN), Tomek Links and K-means clustering in different sequences.

We evaluated 35 configurations, including a non-augmented baseline, with XGBoost, Random Forest (RF) and a feed-forward neural network (FNN). Five seeds per configuration and classifier give 525 runs per dataset and **1,050 reported runs** in total.

The primary benchmark uses credit card transactions from the Université Libre de Bruxelles (ULB). The secondary analysis uses the Base scenario of the Bank Account Fraud (BAF) dataset, a synthetic dataset of bank account applications. BAF rankings are descriptive because some configurations used different subsamples.

[Reproduce the reported summaries](#reproduce-the-reported-summaries) · [Software environment](#software-environment) · [Run the models](#run-the-models) · [Citation and data sources](#citation-and-data-sources)

## Using the archive

1. Download the [code and results package](https://github.com/basantnabil-hub/fraud-detection-pipeline-ordering/blob/4ec828c507ab9d5ba596087877c9d8154d9ec191/fraud-detection-pipeline-ordering.rar). If you use GitHub’s **Download ZIP**, extract the outer ZIP first.
2. Extract the RAR file with a RAR5-compatible utility such as 7-Zip 23 or later, WinRAR or `unrar`. Some older versions of `unar` stop with a read error on two files in `Code/`.
3. Start in the directory containing `Code/` and `Results/`. Leave the six ZIP files inside the dataset directories intact. The examples read them directly.

### Study records

The six ZIP files contain 1,140 successful runs. The reported analysis uses the 35 configurations in `Results/paper_pipelines.csv`. This excludes 90 exploratory runs across `smote_plus_gan_5050`, `cluster_enn_gan` and `cluster_gan_enn`. The included sequential SMOTE+GAN configuration has the identifier `union`.

### Historical report labels

All six `*_FINAL_REPORT.txt` files display a fixed 5% target, and the three BAF reports also display a credit card dataset label. The original reports are preserved. Use the directory names below to identify the datasets. Use the individual JSON records and per-seed CSVs to reproduce the results.

| Archive directory | Dataset | Reported runs |
| --- | --- | ---: |
| `Results/CC Dataset/` | ULB credit card transactions | 525 |
| `Results/BAF Dataset/` | BAF Base account applications | 525 |

The study targeted **10% fraud at the end of the final augmentation stage**. Subsequent cleaning could raise the proportion by removing legitimate records. The baseline retained the original class distribution. In SMOTE+GAN, 5% was the intermediate target after SMOTE.

## Match the archive to the supplement

| Supplementary material | Archived source |
| --- | --- |
| S1(a–d) and S5 — ULB and BAF performance and error counts | Use the per-seed CSV for each dataset. Rank configurations within each classifier using unrounded means. |
| S1(e) — Sensitivity to matched ULB fraud records | Use per-seed true-positive (TP) and false-positive (FP) counts from the ULB CSV and matched fraud counts from S1(a). |
| S1(f–g) — ULB performance at 284 alerts | Read `metrics` fields `Recall@0.5%` and `test_fraud_count` in each ULB run record. |
| S2 — Training records removed | Use `Results/cleaning_counts_per_seed.csv` and `Results/cleaning_counts.csv`. |
| S3(a–b) and S4 — Paired precision comparisons | Pair ULB per-seed results by classifier and seed. S3(a–b) compares GAN-SMOTE with SMOTE-GAN. S4 compares cleaning positions. |
| S3(c) — ULB synthetic sample allocation and precision | Read `GAN_GENERATED` and `SMOTE_GENERATED` under `sample_origins` for `union`, `gan_smote` and `smote_gan`. Use the ULB CSV for precision at 0.35. |
| S6(a–h) — Threshold sensitivity and F1-score ranks | Read `threshold_analysis` for the nine grid thresholds and `metrics` for 0.35. |
| S6(i) — BAF F1-score and PR-AUC ranks | Rank all 35 configurations within each classifier using the BAF per-seed CSV. |

## Reproduce the reported summaries

Run the Python examples in order in one session. The first example requires pandas (`python -m pip install pandas`). The paired tests also require SciPy (`python -m pip install scipy`). These examples use the archived outputs and require no model training. Only the final check of matched ULB records requires the original `creditcard.csv` and scikit-learn.

### Load and check the per-seed results

```python
from pathlib import Path

import pandas as pd

root = Path('Results')
pipeline_labels = pd.read_csv(root / 'paper_pipelines.csv')
runs = pd.concat([
    pd.read_csv(root / 'CC Dataset' / 'CC_per_seed_long.csv'),
    pd.read_csv(root / 'BAF Dataset' / 'BAF_per_seed_long.csv'),
], ignore_index=True)

keys = ['dataset', 'classifier', 'pipeline']
seeds = {42, 456, 1011, 2566, 9842}
model_order = ['xgb', 'rf', 'nn']
model_names = {'xgb': 'XGBoost', 'rf': 'RF', 'nn': 'FNN'}
assert len(pipeline_labels) == 35 and set(runs['pipeline']) == set(pipeline_labels['pipeline'])
assert set(runs['dataset']) == {'CC', 'BAF'}
assert set(runs['classifier']) == {'xgb', 'rf', 'nn'}
assert len(runs) == 1050 and runs['success'].all()
assert runs.groupby('dataset').size().eq(525).all()
assert not runs.duplicated(keys + ['seed']).any()
assert runs.groupby(keys)['seed'].agg(set).map(lambda group: group == seeds).all()
assert runs['used_threshold'].eq(0.35).all()

metrics = ['Precision', 'Recall', 'F1', 'MCC', 'PR_AUC', 'ROC_AUC', 'FP', 'FN']
summary = runs.groupby(keys)[metrics].agg(['mean', 'std'])  # sample SD across five seeds
print(summary.xs(('CC', 'baseline'), level=['dataset', 'pipeline'])[['F1', 'MCC']].round(4))

baf = runs.loc[runs['dataset'] == 'BAF']
mean_f1 = baf.groupby(['classifier', 'pipeline'])['F1'].mean()
ranks = mean_f1.groupby(level='classifier').rank(ascending=False, method='min')
print(ranks[ranks == 1])
```

At the 0.35 threshold, the baseline had the highest mean F1-score and Matthews correlation coefficient (MCC) on ULB for all three classifiers. Its mean F1-scores were 0.8746 for XGBoost, 0.8783 for RF and 0.8396 for FNN. On BAF, `smote_enn` ranked first by mean F1-score for XGBoost and RF, and `cluster_smote_gan_enn` ranked first for FNN. Ranks use unrounded means.

### Compare ULB precision by augmentation order (Table S3(a–b))

This comparison pairs GAN-SMOTE and SMOTE-GAN by seed within each classifier. A positive difference means higher precision for GAN-SMOTE. The two configurations differ in both stage order and synthetic sample allocation. The paired comparison uses these two configurations only.

The conventional paired t-test and the overlap-corrected sensitivity analysis each use a separate Holm adjustment across three classifiers. The correction uses the original ULB training and test sizes for all classifiers, including the FNN, which reserves part of its training data for internal monitoring.

```python
from math import sqrt
from scipy.stats import t

pair = runs.loc[runs['dataset'].eq('CC') &
                runs['pipeline'].isin(['gan_smote', 'smote_gan'])]
wide = pair.pivot(index=['classifier', 'seed'], columns='pipeline', values='Precision')
gaps = wide['gan_smote'] - wide['smote_gan']
by_model = gaps.groupby(level='classifier').agg(['count', 'mean', 'std'])
assert by_model['count'].eq(5).all()

for name, factor in [('paired', sqrt(1 / 5)),
                     ('corrected', sqrt(1 / 5 + 56962 / 199364))]:
    statistic = by_model['mean'] / (by_model['std'] * factor)
    p = pd.Series(2 * t.sf(statistic.abs(), df=4), index=statistic.index).sort_values()
    holm = (p * list(range(len(p), 0, -1))).cummax().clip(upper=1)
    by_model[name + '_holm_p'] = holm

print(by_model.loc[model_order, ['mean', 'paired_holm_p', 'corrected_holm_p']].round(4))
```

Differences were calculated before rounding. The five splits overlap, so the comparisons are exploratory. None of the overlap-corrected Holm p-values was below 0.05.

| Classifier | Mean precision difference | Paired test, Holm p | Overlap correction, Holm p |
| --- | ---: | ---: | ---: |
| XGBoost | 0.1449 | 0.0196 | 0.0870 |
| RF | 0.0793 | 0.0196 | 0.0870 |
| FNN | 0.0622 | 0.0850 | 0.2177 |

### Read the six result archives

This block collects the threshold results for Table S6, the allocation counts for Table S3(c) and the fixed-alert results for Table S1(f–g). Each of the 1,050 selected runs contributes ten observations, one at the study threshold of 0.35 and nine at thresholds from 0.10 to 0.90. The grid describes test-set sensitivity. It was not used to choose a new threshold.

```python
import json
from math import sqrt
from zipfile import ZipFile

paper_pipelines = set(pipeline_labels['pipeline'])
allocation_ids = ['union', 'gan_smote', 'smote_gan']
thresholds = [0.10, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
records = []
allocations = []
fixed_alerts = []

def grid_row(key, threshold, entry):
    tp, fp, tn, fn = (int(entry[k]) for k in ['TP', 'FP', 'TN', 'FN'])
    den = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return (*key, threshold, f1, precision, mcc, tp + fp)

for dataset, folder in [('CC', 'CC Dataset'), ('BAF', 'BAF Dataset')]:
    archives = sorted((root / folder).glob('*.zip'))
    assert len(archives) == 3
    for archive in archives:
        with ZipFile(archive) as z:
            for name in z.namelist():
                if 'individual_runs/' not in name or not name.endswith('.json'):
                    continue
                run = json.loads(z.read(name))
                pipeline = run['pipeline']
                if not run['success'] or pipeline not in paper_pipelines:
                    continue
                key = (dataset, run['classifier'], pipeline, run['seed'])
                for entry in run['threshold_analysis']:
                    threshold = round(entry['threshold'], 2)
                    if threshold in thresholds and threshold != 0.35:
                        records.append(grid_row(key, threshold, entry))
                metrics = run['metrics']
                assert metrics['used_threshold'] == 0.35
                records.append(grid_row(key, 0.35, metrics))
                if dataset == 'CC':
                    assert int(metrics['n_test'] * 0.005) == 284 and metrics['test_fraud_count'] == 98
                    detected = metrics['Recall@0.5%'] * metrics['test_fraud_count']
                    assert abs(detected - round(detected)) < 1e-8
                    fixed_alerts.append((*key, round(detected)))
                if dataset == 'CC' and pipeline in allocation_ids:
                    origins = run['sample_origins']
                    allocations.append((*key, int(origins['GAN_GENERATED']),
                                        int(origins['SMOTE_GENERATED'])))

sweep = pd.DataFrame(records, columns=keys + ['seed', 'threshold', 'F1', 'Precision', 'MCC', 'Alerts'])
assert len(sweep) == 10500
assert not sweep.duplicated(keys + ['seed', 'threshold']).any()
assert sweep.groupby(keys + ['threshold'])['seed'].agg(set).map(lambda group: group == seeds).all()
assert sweep.groupby(keys)['threshold'].agg(set).map(lambda group: group == set(thresholds)).all()

assert sweep.loc[sweep['threshold'].eq(0.35), 'Alerts'].gt(0).all()
```

### Reproduce the threshold and metric rankings (Table S6)

```python
# Table S6(a). Compute the paired precision gap before rounding.
ulb = sweep.loc[sweep['dataset'].eq('CC')]
precision = ulb.groupby(['classifier', 'threshold', 'pipeline'])['Precision'].mean().unstack()
comparison = precision[['gan_smote', 'smote_gan']].copy()
comparison['gap'] = comparison['gan_smote'] - comparison['smote_gan']
assert comparison['gap'].gt(0).all() and len(comparison) == 30
print(comparison.round(4))

# Tables S6(b–g). Compute ranks before filtering to the four displayed configurations.
baf_grid = sweep.loc[sweep['dataset'].eq('BAF')]
values = baf_grid.groupby(['classifier', 'threshold', 'pipeline'])[['Precision', 'F1', 'MCC']].mean()
values['rank'] = values.groupby(level=['classifier', 'threshold'])['F1'].rank(
    ascending=False, method='min').astype(int)
subset = ['baseline', 'smote_enn', 'gan_smote', 'smote_gan']
for model in model_order:
    frame = values.loc[model]
    print(frame[frame.index.get_level_values('pipeline').isin(subset)].round(4))
    print(frame['rank'].unstack('threshold').reindex(index=pipeline_labels['pipeline'],
                                                       columns=thresholds).to_string())

# Table S6(h). Rank the ULB baseline among all 35 configurations.
mean_grid = ulb.groupby(['classifier', 'threshold', 'pipeline'])['F1'].mean()
grid_ranks = mean_grid.groupby(level=['classifier', 'threshold']).rank(ascending=False, method='min')
baseline_ranks = grid_ranks.xs('baseline', level='pipeline').unstack('threshold')
print(baseline_ranks.reindex(index=model_order, columns=thresholds).astype(int))

# Table S6(i). Compute BAF mean F1 and PR-AUC and rank all 35 configurations.
baf_means = runs.loc[runs['dataset'].eq('BAF')].groupby(['classifier', 'pipeline'])[['F1', 'PR_AUC']].mean()
baf_ranks = baf_means.groupby(level='classifier').rank(ascending=False, method='min').astype(int)
baf_table = baf_means.join(baf_ranks.add_suffix('_rank'))
selected = pd.MultiIndex.from_product([model_order, ['baseline', 'smote_enn']],
                                      names=['classifier', 'pipeline'])
print(baf_table.reindex(selected)[['F1', 'F1_rank', 'PR_AUC', 'PR_AUC_rank']].round(4))
```

The grid uses a positive prediction for scores at or above each threshold. When no fraud alerts were raised, precision, F1-score and MCC were recorded as zero before averaging. This occurred only on BAF and never at 0.35.

Expected ULB baseline F1 ranks (Table S6(h))

| Classifier | 0.10 | 0.20 | 0.30 | 0.35 | 0.40 | 0.50 | 0.60 | 0.70 | 0.80 | 0.90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 1 | 1 | 1 | 1 | 1 | 2 | 2 | 1 | 15 | 35 |
| RF | 1 | 1 | 1 | 1 | 6 | 27 | 35 | 35 | 35 | 35 |
| FNN | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 | 6 | 7 |

Expected BAF results (Table S6(i))

| Classifier | Configuration | Mean F1-score | F1 rank | Mean PR-AUC | PR-AUC rank |
| --- | --- | ---: | ---: | ---: | ---: |
| XGBoost | Baseline | 0.1224 | 33 | 0.1480 | 28 |
| XGBoost | SMOTE-ENN | 0.2220 | 1 | 0.1536 | 12 |
| RF | Baseline | 0.0127 | 35 | 0.1131 | 27 |
| RF | SMOTE-ENN | 0.1739 | 1 | 0.1023 | 31 |
| FNN | Baseline | 0.0992 | 33 | 0.0630 | 17 |
| FNN | SMOTE-ENN | 0.1425 | 2 | 0.0769 | 1 |

F1 uses the main threshold of 0.35. PR-AUC uses the precision–recall curve across thresholds. Both rankings use unrounded five-seed means, with rank 1 indicating the highest mean. The BAF comparisons remain descriptive because some configurations used different subsamples.

### Check synthetic sample allocation on ULB (Table S3(c))

The three configurations below each have 15 records, one for every combination of three classifiers and five seeds. The code checks all 45 records and reports the number of synthetic fraud records **per training partition**. It also reproduces the GAN share and mean precision at 0.35.

```python
counts = pd.DataFrame(allocations, columns=keys + ['seed', 'GAN', 'SMOTE'])
counts['Total'] = counts['GAN'] + counts['SMOTE']
assert len(counts) == 45 and not counts.duplicated(keys + ['seed']).any()
assert set(counts['pipeline']) == set(allocation_ids)
assert counts.groupby('pipeline').size().eq(15).all()
assert counts.groupby(keys)['seed'].agg(set).map(lambda group: group == seeds).all()
assert counts.groupby('pipeline')[['GAN', 'SMOTE', 'Total']].nunique().eq(1).all().all()
assert counts['Total'].eq(21769).all()

allocation = counts.groupby('pipeline')[['SMOTE', 'GAN', 'Total']].first().loc[allocation_ids]
allocation['GAN share (%)'] = (100 * allocation['GAN'] / allocation['Total']).round(1)
precision_035 = (runs.loc[runs['dataset'].eq('CC')]
                 .groupby(['pipeline', 'classifier'])['Precision'].mean()
                 .unstack().loc[allocation_ids, model_order].rename(columns=model_names))
print(allocation.join(precision_035.round(4)))
```

| Configuration | Archive ID | SMOTE | GAN | Total | GAN share |
| --- | --- | ---: | ---: | ---: | ---: |
| SMOTE+GAN | `union` | 10,130 | 11,639 | 21,769 | 53.5% |
| GAN-SMOTE | `gan_smote` | 9,410 | 12,359 | 21,769 | 56.8% |
| SMOTE-GAN | `smote_gan` | 7,948 | 13,821 | 21,769 | 63.5% |

All three configurations generated the same total number of synthetic fraud records. The allocation between stages differed. SMOTE+GAN used an intermediate fraud proportion of approximately 5%, GAN-SMOTE used 6% and SMOTE-GAN used 4%.

### Compare a fixed threshold with 284 alerts (Table S1(f–g))

Each ULB test set had 56,962 transactions, including 98 fraud cases. The post hoc comparison uses the highest-scoring 0.5% of transactions for each model. Rounding down gives 284 alerts per test set. Multiplying the archived recall at that review capacity by 98 recovers the number of detected fraud cases. This calculation is independent of the 0.35 decision threshold.

```python
fixed = pd.DataFrame(fixed_alerts, columns=keys + ['seed', 'TP_284'])
assert len(fixed) == 525 and not fixed.duplicated(keys + ['seed']).any()
cc = runs.loc[runs['dataset'].eq('CC')].merge(fixed, on=keys + ['seed'], validate='one_to_one')
assert len(cc) == 525
cc['recall_284'] = cc['TP_284'] / 98
print(cc.groupby(['classifier', 'pipeline'])['recall_284'].agg(['mean', 'std']).round(4).to_string())

selected = ['baseline', 'enn_smote_gan']
review = (cc.loc[cc['pipeline'].isin(selected)]
          .groupby(['classifier', 'pipeline'])[['TP', 'FP', 'TP_284']].mean())
print(review.loc['xgb'].round(1))
detected = review['TP_284'].unstack().loc[model_order, selected]
detected['difference'] = detected['enn_smote_gan'] - detected['baseline']
print(detected.rename(index=model_names).round(1))
```

At the fixed threshold of 0.35, XGBoost with ENN-SMOTE-GAN detected an average of 5.2 additional fraud cases and generated 28.2 additional false alerts per ULB test set.

| XGBoost configuration | Fraud cases detected at 0.35 | False alerts at 0.35 |
| --- | ---: | ---: |
| Baseline | 80.2 | 5.2 |
| ENN-SMOTE-GAN | 85.4 | 33.4 |

At a fixed review capacity of 284 alerts, the difference is the mean number of fraud cases detected by ENN-SMOTE-GAN minus the corresponding classifier’s own baseline. These five-seed comparisons are descriptive.

| Classifier | Baseline | ENN-SMOTE-GAN | Difference per test set |
| --- | ---: | ---: | ---: |
| XGBoost | 88.0 | 87.8 | −0.2 |
| RF | 87.2 | 87.4 | +0.2 |
| FNN | 84.2 | 86.0 | +1.8 |

### Check ULB duplicate overlap before augmentation

Place the original `creditcard.csv` in the working directory and install scikit-learn (`python -m pip install scikit-learn`). This example recreates the stratified splits in `data_prep.py`. It counts each test row once when all 30 feature values and its label match at least one original training row. The validation rows are excluded from the training set before checking for matches.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ulb = pd.read_csv('creditcard.csv')
labels = ulb['Class'].to_numpy()
groups = ulb.groupby(list(ulb.columns), sort=False, dropna=False).ngroup().to_numpy()
indices = np.arange(len(ulb))
print('seed, matching test rows, matching fraud test rows')
for seed in [42, 456, 2566, 1011, 9842]:
    pool, test = train_test_split(indices, test_size=0.20, stratify=labels, random_state=seed)
    train, _ = train_test_split(pool, test_size=0.125, stratify=labels[pool], random_state=seed)
    match = np.isin(groups[test], groups[train])
    print(seed, int(match.sum()), int(labels[test][match].sum()))
```

The rows follow execution order. Table S1(a) lists the same counts by seed.

| Seed | Matching test records | Matching fraud records |
| ---: | ---: | ---: |
| 42 | 319 | 8 |
| 456 | 270 | 3 |
| 2566 | 301 | 4 |
| 1011 | 326 | 6 |
| 9842 | 280 | 5 |

A match establishes equality of the 30 recorded predictors and the label. It cannot establish whether two rows represent the same underlying transaction. Table S1(e) uses the matched fraud counts to calculate a lower bound on the precision difference with the remaining predictions held fixed.

## Files and metric conventions

| Path under `Results/` | Contents |
| --- | --- |
| `paper_pipelines.csv` | Internal identifiers and manuscript labels for the 35 configurations. |
| `CC Dataset/CC_per_seed_long.csv` and `BAF Dataset/BAF_per_seed_long.csv` | 525 runs each. These files are the starting point for the paper’s five-seed tables. |
| `cleaning_counts_per_seed.csv` | Per-run counts of original legitimate and fraud rows removed, with paths to the source records. |
| `cleaning_counts.csv` | Means and sample standard deviations of legitimate-row removals. |
| Three ZIPs per dataset directory | One per classifier. Each contains 190 successful run JSON files under `individual_runs/`, alongside summary and diagnostic outputs. |

- Precision, recall, F1-score, MCC and confusion counts in the per-seed CSVs use the fixed threshold of 0.35. PR-AUC is the trapezoidal area under the precision–recall curve (`precision_recall_curve` followed by `auc(recall, precision)`). ROC-AUC and PR-AUC use the scores across decision thresholds. For the paper, read PR-AUC from `metrics.AUC_PR` in each run record. The auxiliary `synthetic_quality` diagnostics are separate from the main evaluation.
- Calculate the sample standard deviation across five seeds (`ddof=1`) for each reported value. Some historical summaries use population standard deviations and include the three exploratory configurations. Use the per-seed results for the manuscript and supplementary tables.
- In each run record, `metrics.used_threshold` is 0.35 for the main classification results. The nested `metrics.default_threshold` object reports a separate diagnostic at 0.50. The historical field `operational_metrics.investigation_load` counts false positives only. To calculate total alerts at a given threshold, add the true and false positives at that threshold (`TP + FP`).
- Each JSON’s top-level `threshold_analysis` holds metrics at 0.10 through 0.90 in 0.10 increments. Its `metrics` object holds the main result at 0.35. The saved XGBoost arrays contain 2,000 scores per run. Use the archived `Recall@0.5%` field for the 284-alert analysis. Profit fields in historical outputs use fixed illustrative cost assumptions.

## Software environment

The reported results come from the 1,050 runs completed in Google Colab on an NVIDIA T4 GPU from **6 to 27 June 2026**. The 6 June session used TensorFlow 2.19.0. Matplotlib 3.10.0 generated the archived plots. The dates in the ZIP filenames differ from the execution dates recorded in the individual JSON files.

The table lists the software versions recorded in Google Colab during **selected ULB and BAF reruns on 31 October 2026 (UTC)**. The manuscript and supplementary tables use the June results throughout.

| Software | Version | Software | Version |
| --- | --- | --- | --- |
| Python | 3.13 | TensorFlow | 2.21.0 |
| NumPy | 2.1.3 | Keras | 3.15.1 |
| pandas | 2.2.3 | PyTorch | 2.11.0+cu130 |
| SciPy | 1.16.3 | Matplotlib | 3.10.0 |
| scikit-learn | 1.6.1 | joblib | 1.6.0 |

The implementation used XGBoost for gradient boosting and imbalanced-learn for SMOTE, ENN and Tomek Links. It used scikit-learn for preprocessing, K-means and RF, TensorFlow/Keras for the FNN, and PyTorch for the guided GAN.

## Run the models

Obtain the original dataset separately. The default input filenames are `creditcard.csv` for [ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and `Base.csv` for [BAF](https://github.com/feedzai/bank-account-fraud). ULB contains 284,807 transactions with target `Class`. The BAF loader selects a stratified 250,000-row subsample with target `fraud_bool`.

The current runner selects a BAF subsample when loading the dataset and then applies the five split seeds to that subsample. Some historical batches used different subsamples. Reproduce the reported BAF ranks from the archived results. A fresh training run may give different ranks.

For a new training run, use Python 3.10 or later and choose a version supported by both TensorFlow and PyTorch. The maintained code imports the model libraries when starting the runner, including for a tree-only batch.

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or macOS, or `.venv\Scripts\activate` in the Windows command prompt. Install the training dependencies and inspect the options. The installation command uses unpinned packages for a new environment.

```bash
python -m pip install numpy pandas scipy scikit-learn imbalanced-learn xgboost matplotlib tensorflow torch
python Code/run.py --help
```

For a five-seed ULB baseline, replace the path with the local dataset path.

```bash
python Code/run.py --dataset ulb --data-path /path/to/creditcard.csv --classifier rf --pipelines baseline --output-name ulb_rf_baseline
```

For the paired XGBoost comparison, select the pipeline names individually.

```bash
python Code/run.py --dataset ulb --data-path /path/to/creditcard.csv --classifier xgb --pipelines gan_smote smote_gan --output-name ulb_xgb_order
```

`--classifier all --pipelines all` schedules 525 runs for one dataset. For BAF, pass `--dataset baf`, the path to `Base.csv` and a separate output name. For local runs, specify `--data-path`. The runner writes to `./thesis_experiments/<dataset>_<output-name>/`. Use a fresh output name when changing the data or configuration because the runner can reuse successful runs saved under the same name.

Calling `python Code/run.py` without arguments opens the interactive menu. The default paths are `/content/creditcard.csv` and `/content/Base.csv`. In Colab, use `%run Code/run.py` from the extracted project directory.

## Implementation details

| Module in `Code/` | Role |
| --- | --- |
| `config.py`, `data_prep.py` | Settings, dataset selection, preparation, stratified splitting and feature scaling. |
| `sampling_ops.py`, `cluster_ops.py` | Global and within-cluster SMOTE, majority-class ENN and Tomek Links. |
| `gan_wrappers.py`, `pipelines.py` | Generator implementations, pipeline definitions, stage targets and row-origin tracking. |
| `classifiers.py`, `train_eval.py` | Classifier construction, fitting and scoring. |
| `run.py` | Entry point, seeds, batch selection, metric aggregation and output files. |

### Splitting, preprocessing and training

- The stratified split allocates 70% to training, 10% to validation and 20% to testing. The execution seed order is 42, 456, 2566, 1011 and 9842. Constant-feature removal and standardization are fitted on the training partition. Augmentation and cleaning use the training data only.
- The decision threshold of 0.35 was selected using preliminary ULB validation results and then fixed for all configurations and classifiers on both datasets. The outer validation partition was not used for fitting or threshold selection in the final runs.
- The FNN reserves 10% of its shuffled training input for internal monitoring, after resampling for augmented configurations. It uses the final weights after 100 epochs.

### Augmentation and cleaning

- The default `smotified` backend implements a guided GAN in PyTorch. The discriminator uses original training fraud as its real examples. The generator’s guidance pool includes the fraud samples available at the GAN stage. When SMOTE precedes the GAN, this pool can include synthetic samples. The code also supports an optional `ctgan` backend.
- A `cluster_` prefix means that K-means with five clusters is fitted immediately before SMOTE. SMOTE operates within clusters. The GAN and cleaning steps operate on the combined training set.
- ENN and Tomek Links remove only legitimate records. ENN removes a legitimate record if any of its three nearest neighbors is fraudulent. Tomek Links removes the legitimate member of a mutual nearest-neighbor pair with opposite labels. After SMOTE, synthetic fraud records can influence which legitimate records ENN removes. All 1,050 study runs recorded zero fraud removals.

### BAF preprocessing and interpretation

The loader fixes category levels from the full Base file before subsampling. It drops `month` and `device_fraud_count`. It treats −1 as missing in `prev_address_months_count`, `current_address_months_count`, `bank_months_count` and `device_distinct_emails_8w`, and adds a missing-value indicator for `prev_address_months_count`. Numerical medians are calculated on the selected subsample. Imputation and one-hot encoding occur before splitting.

Negative values of `intended_balcon_amount` and values of −1 in `session_length_in_minutes` remain numeric inputs in the implementation. Question 7 of the [BAF datasheet](https://github.com/feedzai/bank-account-fraud/blob/main/documents/datasheet.pdf) identifies both as missing values. Augmentation operates on the numerical representation, so synthetic rows can contain fractional or otherwise invalid one-hot encodings.

Some historical configurations used different subsamples. The recorded test-index checksums cover only the first 2,000 test positions within each reindexed subsample. Matching checksums cannot establish whether two test sets contain identical original applications. Table S5 therefore reports the BAF comparisons descriptively.

## Citation and data sources

When citing this work, identify the manuscript and the repository commit used to obtain the code or results. [Project repository](https://github.com/basantnabil-hub/fraud-detection-pipeline-ordering)

> Radwan, B.N.; Hassanein, E.E.; Mohy, N.N. A Pipeline Ordering Framework for Hybrid Data Augmentation and Cleaning in Fraud Detection Under Extreme Class Imbalance. Unpublished manuscript. [Code and results at commit `4ec828c507ab9d5ba596087877c9d8154d9ec191`](https://github.com/basantnabil-hub/fraud-detection-pipeline-ordering/tree/4ec828c507ab9d5ba596087877c9d8154d9ec191).

The ULB and BAF datasets are not redistributed in this archive. Obtain them from the original sources listed above and follow their respective terms of use.
