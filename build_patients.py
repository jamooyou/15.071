"""Build the simulated ED patients for triage.html (writes patients.js).

Each simulated patient joins two unlinked records (option 3, simulated linkage):
  - a Framingham test-set participant, scored by the Project1 L1 logistic model
  - a PTB-XL test-set (fold 10) EKG from a patient of the same sex and similar age,
    scored by the Project1 EKG-only CNN

The L1 model is refit here exactly as in Project1/project.ipynb (same split, same
StandardScaler + liblinear L1 pipeline, C chosen from the same grid), so no Colab
run is needed for the Framingham stream.

EKG stream: put ptbxl_predictions.csv (saved by project.ipynb cell 51) and
ptbxl_database.csv (from the PTB-XL download) next to this script, then rerun.
Without them, the EKG probabilities are placeholders, and the interface labels them that way.

Run:  python build_patients.py
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "Project1", "data.csv")
PRED_CSV = os.path.join(HERE, "ptbxl_predictions.csv")
DB_CSV = os.path.join(HERE, "ptbxl_database.csv")
OUT = os.path.join(HERE, "patients.js")

THRESHOLD = 1 / 3  # payoff-matrix threshold, used for both streams in Project1
SEED = 15071

# ---------------------------------------------------------------- Framingham stream
FEATURES = ['sex', 'totchol', 'age', 'sysbp', 'diabp', 'cursmoke', 'cigpday', 'bmi', 'diabetes',
            'bpmeds', 'heartrte', 'glucose', 'educ', 'prevchd', 'prevap', 'prevmi', 'prevstrk']
fram = pd.read_csv(DATA)
fram = fram[FEATURES + ['mi_fchd']].dropna()
X, y = fram.drop("mi_fchd", axis=1), fram["mi_fchd"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1234, stratify=y)

Cs = np.logspace(-3, 2, 30)
best_C = Cs[np.argmin(np.abs(Cs - 0.0788))]  # value selected by 10-fold CV in project.ipynb
l1_model = make_pipeline(StandardScaler(),
                         LogisticRegression(penalty="l1", C=best_C, solver="liblinear", max_iter=5000))
l1_model.fit(X_train, y_train)
scaler, lr = l1_model[0], l1_model[-1]

p_test = l1_model.predict_proba(X_test)[:, 1]
print(f"L1 refit: C={best_C:.4f}, test AUC={roc_auc_score(y_test, p_test):.3f} (notebook: 0.737)")
print(pd.Series(lr.coef_[0], index=FEATURES).round(3).sort_values(key=abs, ascending=False).to_string())

# ---------------------------------------------------------------- patient design
# One patient per cell of the tier grid, plus one whose EKG is still pending.
DESIGN = [
    # fram_high, ekg_high (None = pending)
    (True, True),
    (False, True),
    (True, False),
    (False, False),
    (True, None),
]
DEMOGRAPHICS = [  # fictional
    {"mrn": "E4410287", "arrival": "07:42",
     "complaint": "Chest pain - substernal pressure x 45 min, radiating to left arm, diaphoretic"},
    {"mrn": "E4410293", "arrival": "07:58",
     "complaint": "Chest pain - intermittent tightness since last night, worse with exertion"},
    {"mrn": "E4410301", "arrival": "08:05",
     "complaint": "Chest pain - burning, epigastric/lower chest, 2 hrs after meal"},
    {"mrn": "E4410318", "arrival": "08:21",
     "complaint": "Chest pain - sharp, left-sided, worse with deep breath"},
    {"mrn": "E4410322", "arrival": "08:34",
     "complaint": "Chest pain - pressure at rest x 20 min, mild shortness of breath"},
]
NAMES = {  # fictional, assigned after the Framingham record fixes the patient's sex
    "M": ["Harlan, Walter", "Okafor, Daniel", "Lindqvist, Mark", "Castellano, Joseph", "Brennan, Hugh"],
    "F": ["Harlan, Dorothy", "Brennan, Ruth", "Okafor, Grace", "Lindqvist, Ingrid", "Castellano, Joan"],
}

rng = np.random.default_rng(SEED)
test = X_test.copy()
test["p_fram"] = p_test
test["outcome"] = y_test.values
pool_high = test[(test.p_fram >= 0.40) & test.age.between(45, 70)]
pool_low = test[(test.p_fram <= 0.20) & test.age.between(40, 70)]

# EKG predictions, if available locally
have_ekg = os.path.exists(PRED_CSV) and os.path.exists(DB_CSV)
if have_ekg:
    preds = pd.read_csv(PRED_CSV)
    preds = preds[preds.split == "test"]
    db = pd.read_csv(DB_CSV, usecols=["ecg_id", "age", "sex"])
    db["age"] = db["age"].clip(upper=90)
    ekg_pool = preds.merge(db, on="ecg_id")
    print(f"EKG stream: {len(ekg_pool)} PTB-XL test-set predictions loaded")
else:
    print("EKG stream: ptbxl_predictions.csv / ptbxl_database.csv not found -> placeholder EKG probabilities")
PLACEHOLDER_P = {True: [0.88, 0.71], False: [0.07, 0.12]}

used_fram, used_ekg = set(), set()
patients = []
for i, ((fram_high, ekg_high), demo) in enumerate(zip(DESIGN, DEMOGRAPHICS)):
    pool = (pool_high if fram_high else pool_low).drop(index=list(used_fram), errors="ignore")
    row = pool.loc[rng.choice(pool.index)]
    used_fram.add(row.name)

    ekg = {"status": "pending"}
    if ekg_high is not None:
        if have_ekg:
            ptb_sex = 0 if row.sex == 1 else 1  # Framingham 1=male/2=female; PTB-XL 0=male/1=female
            cand = ekg_pool[(ekg_pool.sex == ptb_sex) & ((ekg_pool.age - row.age).abs() <= 3)
                            & ((ekg_pool.p_ekg >= THRESHOLD) == ekg_high)
                            & ~ekg_pool.ecg_id.isin(used_ekg)]
            e = cand.loc[rng.choice(cand.index)]
            used_ekg.add(e.ecg_id)
            ekg = {"status": "resulted", "source": "cnn", "p_mi": round(float(e.p_ekg), 4),
                   "ecg_id": int(e.ecg_id), "ptbxl_age": int(e.age), "label_mi": int(e.mi)}
        else:
            ekg = {"status": "resulted", "source": "placeholder",
                   "p_mi": PLACEHOLDER_P[ekg_high].pop(0), "ecg_id": None}

    sex = "M" if row.sex == 1 else "F"
    patients.append({
        "id": f"pt{i + 1}", "name": NAMES[sex].pop(0), **demo,
        "sex": sex,
        "age": int(row.age),
        "framingham": {f: float(row[f]) for f in FEATURES},
        "framingham_row": int(row.name),
        "ekg": ekg,
    })
    print(f"{patients[-1]['name']:<20} age {int(row.age)} {patients[-1]['sex']}  "
          f"p_fram={row.p_fram:.3f}  ekg={ekg.get('p_mi', 'pending')}")

model = {
    "features": FEATURES,
    "mean": scaler.mean_.round(6).tolist(),
    "scale": scaler.scale_.round(6).tolist(),
    "coef": lr.coef_[0].round(6).tolist(),
    "intercept": round(float(lr.intercept_[0]), 6),
    "C": round(float(best_C), 4),
    "test_auc": round(float(roc_auc_score(y_test, p_test)), 3),
}
payload = {"threshold": THRESHOLD, "ekg_auc": 0.923, "framingham_model": model, "patients": patients}
with open(OUT, "w", encoding="utf-8") as f:
    f.write("// Generated by build_patients.py - do not edit by hand\n")
    f.write("window.TRIAGE_DATA = " + json.dumps(payload, indent=1) + ";\n")
print(f"Wrote {OUT}")
