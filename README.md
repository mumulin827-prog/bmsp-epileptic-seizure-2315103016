# Interpretable Feature-Based EEG Classification for Epileptic Seizure Detection

**Biomedical Signal Processing - Fall 2026**  
**Author:** Runze Lin (Student ID: 2315103016)  
**Instructor:** Dr. DUAN Fang, Huaqiao University  
**Public repository:** <https://github.com/YOUR_GITHUB_USERNAME/bmsp-epileptic-seizure>

## 1. Project Overview

This project asks whether a compact, interpretable set of EEG features can distinguish
seizure activity from non-seizure EEG segments and how well the same pipeline separates
five recorded brain states. The analysis uses the public **Epileptic Seizure Recognition**
dataset distributed on Kaggle. Each row contains 178 consecutive EEG samples (1.025 s at
173.61 Hz) and one label:

| Label | Description | Role |
|---:|---|---|
| 1 | Seizure activity | Positive class in binary analysis |
| 2 | Tumor region | Non-seizure state |
| 3 | Healthy brain area | Non-seizure state |
| 4 | Eyes open | Non-seizure state |
| 5 | Eyes closed | Non-seizure state |

The reproducible pipeline performs dataset acquisition, quality checks, feature extraction,
fold-specific standardization, model training, cross-validation, metric calculation, and
figure generation. It uses only NumPy and pandas for the analysis; ReportLab is used only
to build the two required PDF documents.

## 2. Research Question

**Primary question:** Can a small, explicitly defined set of time-domain, Hjorth, and spectral
features classify seizure versus non-seizure EEG segments with high balanced performance?

**Secondary question:** How does the same interpretable pipeline perform when the four
non-seizure states are retained as separate classes, and which states are most frequently
confused?

The primary evaluation metric is **macro-F1**, because it weights all classes equally.
Accuracy, weighted F1, balanced accuracy, ROC-AUC, sensitivity, and specificity are also
reported.

## 3. Dataset and Quality Assessment

The pipeline downloads the public archive from the Kaggle API endpoint and verifies the
expected CSV structure. The local analysis used the file
`Epileptic Seizure Recognition.csv` with SHA-256:

```text
5ac55c71de5df20d2f47c39300c5b61df18ac5d1c40315e586310b794c32a98b
```

Dataset summary:

| Property | Value |
|---|---:|
| Segments | 11,500 |
| Samples per segment | 178 |
| Sampling frequency | 173.61 Hz |
| Segment duration | 1.025 s |
| Classes | 5 |
| Segments per class | 2,300 |
| Missing feature values | 0 |
| Duplicate feature rows | 0 |
| Unique segment identifiers | 11,500 |

![Class distribution](figures/class_distribution.svg)

![Representative EEG segments](figures/example_waveforms.svg)

The five classes are balanced by construction. The raw signal amplitude is much larger in
the seizure class: its mean within-segment standard deviation is 302.62, compared with
38.42-60.46 in the four non-seizure classes. Seizure segments also have a larger mean line
length (73.47 versus 8.56-19.92), indicating greater sample-to-sample variation.

## 4. Signal Processing and Feature Extraction

The preprocessing stage does not alter the raw waveforms before feature extraction. All
features are calculated independently for each 178-sample segment. Standardization is
then learned from the training folds only and applied to validation/test folds, preventing
information leakage.

The pipeline extracts **32 features**:

| Family | Features | Count |
|---|---|---:|
| Amplitude and distribution | mean, standard deviation, minimum, maximum, median, IQR, range, RMS, skewness, kurtosis | 10 |
| Temporal complexity | zero-crossing rate, line length, Hjorth activity, mobility, complexity | 5 |
| Non-stationarity | mean and standard deviation of four equal time quarters | 8 |
| Spectral power | relative delta (0.5-4 Hz), theta (4-8 Hz), alpha (8-13 Hz), beta (13-30 Hz), gamma (30-45 Hz) | 5 |
| Spectral shape | centroid, bandwidth, normalized entropy, 95% spectral edge | 4 |

The FFT uses the stated sampling frequency of 173.61 Hz and analyses 0.5-45 Hz. Hjorth
parameters provide compact descriptions of signal variance and frequency-like complexity;
line length captures waveform activity; relative band powers describe the distribution of
energy across standard EEG bands.

## 5. Models and Validation Protocol

Five classifiers are compared:

1. **Gaussian Naive Bayes** - a probabilistic baseline assuming class-conditional feature
   independence.
2. **Linear Discriminant Analysis (LDA)** - a linear generative model with a pooled,
   regularized covariance matrix.
3. **Linear Support Vector Machine (one-vs-rest)** - a squared-hinge-loss baseline that
   directly follows the assignment's SVM baseline suggestion.
4. **k-Nearest Neighbours (k = 7)** - a non-parametric local classifier.
5. **Multinomial Softmax Regression** - a linear discriminative model trained with Adam
   and L2 regularization.

All models use the same **5-fold stratified cross-validation** split with random seed 2026.
For each fold, the scaler is fitted on 80% of the data and applied to the held-out 20%.
Model selection is based on mean macro-F1 across folds. Out-of-fold predictions are pooled
for the final confusion matrices and per-class metrics.

The Kaggle CSV does not expose a verified subject identifier. Therefore, the split is
stratified at the segment level. This preserves class balance but may overestimate
generalization to unseen subjects if segments from the same subject appear in different
folds. This limitation is treated explicitly in the discussion.

## 6. Results

### 6.1 Five-fold model comparison

**Binary task: seizure versus non-seizure**

| Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|
| Gaussian NB | 0.9630 ± 0.0032 | 0.9416 ± 0.0050 | 0.9885 ± 0.0014 |
| LDA | 0.9677 ± 0.0031 | 0.9474 ± 0.0054 | 0.9948 ± 0.0033 |
| Linear SVM | 0.9805 ± 0.0030 | 0.9692 ± 0.0050 | 0.9914 ± 0.0017 |
| k-NN (k = 7) | **0.9808 ± 0.0016** | **0.9694 ± 0.0027** | 0.9927 ± 0.0013 |
| Softmax regression | 0.9790 ± 0.0026 | 0.9666 ± 0.0043 | 0.9937 ± 0.0016 |

**Five-class task**

| Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|
| Gaussian NB | 0.6610 ± 0.0130 | 0.6359 ± 0.0122 | 0.9155 ± 0.0028 |
| LDA | 0.6978 ± 0.0114 | 0.6991 ± 0.0110 | 0.9291 ± 0.0045 |
| Linear SVM | 0.7068 ± 0.0077 | 0.6804 ± 0.0094 | 0.9250 ± 0.0059 |
| k-NN (k = 7) | **0.7349 ± 0.0070** | **0.7348 ± 0.0063** | 0.9294 ± 0.0023 |
| Softmax regression | 0.7335 ± 0.0135 | 0.7329 ± 0.0130 | **0.9411 ± 0.0046** |

![Model comparison](figures/model_comparison.svg)

### 6.2 Best-model out-of-fold performance

k-NN (k = 7) has the highest mean macro-F1 in both tasks and is therefore selected by the
pre-specified rule. In the binary task the linear SVM is within 0.0002 macro-F1 of k-NN.
In the five-class task, softmax regression is effectively tied with k-NN (difference in mean
macro-F1 = 0.0019) and has the highest five-class ROC-AUC. The linear SVM is a useful
assignment-aligned baseline: it is strong for binary detection but drops to 0.680 macro-F1
when the four overlapping non-seizure states must be separated.

**Binary task, k-NN (k = 7):**

| Metric | Value |
|---|---:|
| Accuracy | 0.9808 |
| Macro-F1 | 0.9694 |
| Weighted F1 | 0.9806 |
| Balanced accuracy | 0.9612 |
| ROC-AUC | 0.9927 |
| Sensitivity (seizure) | 0.9287 |
| Specificity (non-seizure) | 0.9938 |
| Non-seizure F1 | 0.9881 |
| Seizure F1 | 0.9508 |

Confusion matrix:

|  | Predicted non-seizure | Predicted seizure |
|---|---:|---:|
| True non-seizure | 9,143 | 57 |
| True seizure | 164 | 2,136 |

![Binary confusion matrix](figures/confusion_binary.svg)

**Five-class task, k-NN (k = 7):**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Seizure | 0.9672 | 0.9487 | 0.9579 | 2,300 |
| Tumor region | 0.5879 | 0.5596 | 0.5734 | 2,300 |
| Healthy area | 0.6055 | 0.6013 | 0.6034 | 2,300 |
| Eyes open | 0.8382 | 0.7613 | 0.7979 | 2,300 |
| Eyes closed | 0.6890 | 0.8035 | 0.7419 | 2,300 |

![Five-class confusion matrix](figures/confusion_five_class.svg)

## 7. Interpretation

The binary task is strongly separated by the selected features. Seizure segments have much
higher amplitude, line length, and Hjorth activity than non-seizure segments, while their
Hjorth complexity is lower. The high specificity (0.9938) indicates that non-seizure
segments are rarely flagged as seizure. Sensitivity is lower (0.9287), showing that missed
seizures are the main binary error mode.

Five-class performance is lower (macro-F1 = 0.7348), which is expected because tumor,
healthy, eyes-open, and eyes-closed recordings are all non-seizure states with overlapping
EEG morphology. The largest confusion occurs between tumor-region and healthy-area
segments. Eyes-open and eyes-closed recordings also overlap, although their F1 scores
(0.7979 and 0.7419) are higher than those of tumor and healthy states. Seizure classification
remains strong in the five-class setting (F1 = 0.9579).

Feature importance from the softmax baseline is descriptive rather than causal. The largest
five-class mean absolute weights are associated with Hjorth complexity, line length,
spectral entropy, quarter-four standard deviation, and Hjorth activity. These weights are
available in `results/feature_importance.csv`.

## 8. Limitations

Several limitations qualify the results. First, the public CSV lacks a verified subject
identifier, so the evaluation cannot enforce subject-independent folds. Second, the data
are pre-segmented into balanced one-second windows, whereas clinical deployment involves
continuous recordings, class imbalance, artifacts, and patient-level variability. Third, the
models use handcrafted features and do not learn temporal dependencies directly. Fourth,
the analysis is a course benchmark, not a medical device evaluation, and must not be used
for clinical decisions.

## 9. Reproducibility

### 9.1 Environment

The analysis was executed with Python 3.12, NumPy 2.x, and pandas 2.x. Create an isolated
environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 9.2 Run the complete analysis

From the repository root:

```bash
python run_pipeline.py
```

On the first run, the script downloads the public archive from:

```text
https://www.kaggle.com/api/v1/datasets/download/harunshimanto/epileptic-seizure-recognition
```

To run offline after the CSV is already in `data/`:

```bash
python run_pipeline.py --no-download
```

Optional paths:

```bash
python run_pipeline.py --data-dir data --results-dir results --figures-dir figures
```

### 9.3 Expected runtime and verification

On the course machine, the full 5-fold run completes in approximately 12 seconds
(allow 10-15 seconds depending on CPU) and
prints a line for each fold and model. Run the smoke tests with:

```bash
python -m unittest discover -s tests -v
```

### 9.4 Regenerate the PDF deliverables

After updating `config.json`, run:

```bash
python build_reports.py
```

This creates:

```text
docs/BMSP_Course_Design_Report.pdf
docs/BMSP_Code_Documentation_README.pdf
```

## 10. Repository Structure

```text
bmsp-epileptic-seizure/
├── run_pipeline.py              # Reproducible analysis entry point
├── build_reports.py             # Generates the two PDF deliverables
├── config.json                  # Student details and GitHub URL
├── requirements.txt
├── src/
│   ├── data.py                  # Download, loading, EDA
│   ├── features.py              # 32-feature extraction
│   ├── models.py                # NumPy classifiers, metrics, CV
│   └── visualize.py             # Dependency-free SVG figures
├── tests/
│   └── test_pipeline.py
├── results/
│   ├── metrics.json
│   ├── cv_results.csv
│   ├── classification_report.txt
│   ├── per_class_metrics.csv
│   ├── feature_importance.csv
│   └── predictions_*.csv
├── figures/
│   ├── class_distribution.svg
│   ├── example_waveforms.svg
│   ├── model_comparison.svg
│   └── confusion_*.svg
└── docs/
    ├── BMSP_Course_Design_Report.pdf
    └── BMSP_Code_Documentation_README.pdf
```

The raw dataset archive and CSV are intentionally excluded from version control by
`.gitignore`; the script downloads them automatically. The generated results and figures
are included so that the reported numbers and plots can be checked without rerunning.

## 11. Troubleshooting

If the download fails, retain an authenticated browser session or download the archive
manually from the Kaggle dataset page and place `Epileptic Seizure Recognition.csv` in
`data/`. If a folder already contains artifacts from another run, specify fresh
`--results-dir` and `--figures-dir` paths. The pipeline does not require scikit-learn,
SciPy, Matplotlib, or a GPU.

## 12. References and Data Citation

1. Andrzejak, R. G., Lehnertz, K., Mormann, F., Rieke, C., David, P., & Elger, C. E. (2001).
   Indications of nonlinear deterministic and finite-dimensional structures in time series of
   brain electrical activity. *Physical Review E*, 64, 061907.
2. Tzallas, A. T., Tsipouras, M. G., & Fotiadis, D. I. (2009). Epileptic seizure detection in
   EEGs using time-frequency analysis. *IEEE Transactions on Information Technology in
   Biomedicine*, 13(5), 703-710.
3. Acharya, U. R., Vinitha Sree, S., Swapna, G., Martis, R. J., & Suri, J. S. (2013).
   Automated EEG analysis of epilepsy: A review. *Knowledge-Based Systems*, 45, 147-165.
4. Hjorth, B. (1970). EEG analysis based on time domain properties.
   *Electroencephalography and Clinical Neurophysiology*, 29(3), 306-310.
5. Harun Shimanto. *Epileptic Seizure Recognition*. Kaggle.
   <https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition>

## 13. Assignment Requirements Compliance

| Assignment requirement | Project evidence |
|---|---|
| Choose one public biomedical dataset from the approved list | Epileptic Seizure Recognition EEG dataset (recommended dataset 3), downloaded in `src/data.py` |
| Complete acquisition-to-classification pipeline | Dataset loading and EDA, fold-specific standardization, 32-feature extraction, five classifiers, evaluation, and figures |
| Demonstrate a clear research question | Binary seizure question and five-state secondary question in Section 2 and the course report |
| Follow dataset suggestion: SVM or Random Forest baseline | One-vs-rest linear SVM with squared hinge loss is included in `src/models.py` and all model comparisons |
| Reproducible code and README | Deterministic seed, pinned requirements, tests, README, figures, results, and a single-command pipeline |
| Work individually | Single author: Runze Lin (2315103016) |
| Report entirely in English | Both generated PDFs contain no Chinese characters; checked programmatically |
| Deliver two PDF documents | `docs/BMSP_Course_Design_Report.pdf` and `docs/BMSP_Code_Documentation_README.pdf` |
| GitHub link inside report | `config.json` injects the repository URL into the report; replace the visible placeholder after creating the public repository |
| No Word/Markdown/HTML submission | The two submission artifacts are final PDF files generated by `build_reports.py` |
| Cover page | Excluded from the generated body PDF by request; the student will attach a separately designed cover page |

## 14. License

The project code is released under the MIT License. The dataset remains subject to its
original source terms and citation requirements.
