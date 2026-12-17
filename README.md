# StressLens (working title)

**Context-aware, personalised and explainable stress detection from wearable signals**

Most wearables output a single number ("stress: 72"). This project asks three more useful questions:

1. **Is this really stress, or just movement?** (motion-aware detection)
2. **Is this unusual for *me*?** (personal baseline instead of one global threshold)
3. **What drove it, am I recovering, and can the model be trusted right now?** (explainable report, recovery score, confidence-based referral)

> **Disclaimer:** This is an academic research project. It is not a medical device and makes no clinical claims. Suggestions in the demo are simple rule-based examples.

---

## Contributions

| # | Contribution | How we test it |
|---|---|---|
| 1 | **Motion-aware stress detection**: use accelerometer (ACC) to avoid confusing physical movement with psychological stress | ACC sensor ablation, ACC-stratified analysis, synthetic motion augmentation, and a secondary dataset with daily activity or exercise |
| 2 | **Personal baseline normalisation**: features expressed as deviation from the person's own baseline (z-score) | LOSO: global normalisation vs. baseline-segment vs. rolling EMA baseline; window-length study (2, 5, 10 min) |
| 3 | **Explainable stress report**: probability, main physiological drivers, recovery score, confidence, and a refer-to-manual-check flag | SHAP (feature model), attention weights (deep model), deletion tests for faithfulness, ECE, accuracy-vs-coverage curve |

We use the term **driver attribution** (which signals pushed the prediction), not "cause": the model cannot know *why* a person is stressed in daily life, only which physiological changes it responded to.

### Example output (target)

```
Stress probability : 0.82
Main drivers       : EDA phasic +2.3 sigma, HRV (RMSSD) -1.4 sigma
Motion level       : low (not exercise)
Recovery           : still elevated after 10 min
Confidence         : medium
Suggestion (demo)  : try a slow-breathing exercise
```

---

## Dataset

**WESAD** (Wearable Stress and Affect Detection; Schmidt et al., ICMI 2018): 15 subjects, chest-worn RespiBAN and wrist-worn Empatica E4, with baseline, stress (TSST), amusement and meditation conditions.

| Device | Signals used | Sampling rate |
|---|---|---|
| Wrist (Empatica E4) | BVP, EDA, TEMP, ACC | 64, 4, 4, 32 Hz |
| Chest (RespiBAN) | ECG, EDA, TEMP, ACC, etc. | 700 Hz |

The main experiments use **wrist-only** signals because that is what a smartwatch has; chest signals are used as a reference upper bound.

**Known limitation:** WESAD has no exercise condition and each subject is recorded in one session. Exercise-vs-stress and long-term baseline drift therefore cannot be fully proven on WESAD alone; we test motion robustness with augmentation and a secondary dataset, and state this limitation in the report.

Download WESAD yourself and place it in `data/raw/WESAD/`. Do not commit data to Git.

---

## Methods (planned pipeline)

1. **Preprocessing**: resample/sync, filtering, windowing (60 s and 30 s, 50% overlap), label mapping.
2. **Features**: HRV from BVP (RMSSD, SDNN, pNN50, LF/HF), EDA tonic/phasic and SCR count, TEMP statistics, ACC statistics.
3. **Models**: Random Forest / XGBoost baselines; 1D-CNN; CNN-LSTM; attention-based fusion across sensor channels with an ACC-gated branch.
4. **Personalisation**: per-subject normalisation using only past or baseline-period data (no test labels).
5. **Uncertainty**: MC dropout, temperature scaling, ECE, selective prediction.
6. **Explainability**: SHAP, attention weights, text templates for drivers, recovery score.
7. **Demo**: Streamlit app that replays a subject's data and shows the stress report.

### Evaluation protocol

- **Leave-one-subject-out (LOSO)** cross-validation; no windows of the test subject are used for training.
- Metrics: accuracy, macro-F1, per-subject results, confusion matrices, ECE, accuracy-vs-coverage.
- 5 random seeds for deep models; paired statistical tests across subjects.
- Sensor ablation: remove BVP, EDA, TEMP, ACC individually and in pairs.

---

## Repository structure (planned)

```
stresslens/
  configs/            # YAML experiment configs
  data/
    raw/              # WESAD (not tracked)
    processed/        # cached windows (.npz, not tracked)
  src/
    data/             # loaders, filtering, windowing, LOSO splits
    features/         # HRV, EDA, TEMP, ACC feature extraction
    models/           # cnn1d.py, cnn_lstm.py, attn_fusion.py, gated.py
    personalization/  # baseline normalisation
    uncertainty/      # MC dropout, temperature scaling, selective prediction
    explain/          # SHAP, driver text, recovery score
    report/           # stress report generator
  app/                # Streamlit demo
  notebooks/          # exploration only
  tests/
  results/            # tables and figures
  requirements.txt
  README.md
```

---

## Setup

```bash
git clone <your-repo-url>
cd stresslens
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Suggested `requirements.txt`: `numpy pandas scipy scikit-learn xgboost torch neurokit2 shap matplotlib seaborn pyyaml wandb streamlit pytest`

## Usage (planned commands)

```bash
python -m src.data.preprocess --config configs/data.yaml
python -m src.train --config configs/cnn_lstm_wrist.yaml --seed 0
python -m src.evaluate --config configs/cnn_lstm_wrist.yaml
streamlit run app/demo.py
```

---

## Results

Fill in after experiments (LOSO, mean and std over subjects).

| Model | Signals | Normalisation | Accuracy | Macro-F1 | ECE |
|---|---|---|---|---|---|
| RF / XGBoost | wrist | global | | | |
| 1D-CNN | wrist | global | | | |
| CNN-LSTM | wrist | global | | | |
| CNN-LSTM | wrist | personal baseline | | | |
| Attention fusion + ACC gate | wrist | personal baseline | | | |

---

## Team and roles

| Member | Role |
|---|---|
| A: _name_ | Data and pipeline |
| B: _name_ | Features, baselines, personal baseline |
| C: _name_ | Deep models, motion-aware gating |
| D: _name_ | Explainability, recovery, uncertainty |
| E: _name_ | Integration, demo, documentation, coordination |

Supervisor: _name_

## Timeline

21 Dec 2026 to 7 Mar 2027. See `Stress_Detection_Work_Schedule.pdf`.
Milestones: M1 (10 Jan) baseline, M2 (31 Jan) mid review, M3 (14 Feb) experiments frozen, M4 (28 Feb) draft complete.

## Limitations

- 15 subjects: results vary strongly between individuals.
- Lab-induced stress (TSST) differs from everyday stress.
- No exercise condition in WESAD; motion claims rely on augmentation and a secondary dataset.
- Explanations show model drivers, not psychological causes.
- Not validated clinically.

## References

- Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., Van Laerhoven, K. *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection.* ICMI 2018.
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. *On Calibration of Modern Neural Networks.* ICML 2017.
- Gal, Y., Ghahramani, Z. *Dropout as a Bayesian Approximation.* ICML 2016.
- Lundberg, S., Lee, S. *A Unified Approach to Interpreting Model Predictions (SHAP).* NeurIPS 2017.

## License

Choose a license (e.g., MIT for code). WESAD has its own terms of use; follow them.
