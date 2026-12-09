Project 2: chest pain triage stakeholder interface

This is a simulated interface for chest pain triage in the emergency room developed in
Claude Code. When a chest pain complaint is entered in a patient's chart, two separate 
prediction models run and their results are combined into a triage level: Priority or Standard.

The two models were built in Project 1:
- Background risk: L1-regularized logistic regression on the Framingham Heart
  Study teaching dataset. Predicts hospitalized MI or fatal CHD. Test AUC 0.737.
- EKG: 1D convolutional neural network on PTB-XL 12-lead, 10-second EKGs.
  Predicts MI on EKG. Test AUC 0.923.

This demo combines both risk scores to assign chest pain patients' triage.

1. Running the demo
Open triage.html in any web browser. patients.js must be in the same folder.
No server, installation or internet connection is needed. patients.js contains 
five synthetic patients whose information was taken from the Framingham Heart Study
teaching dataset and PhysioNet EKG dataset. Of note, these two datasets are not linked; 
therefore the linkage of the two datasets in this simulation is demonstrative. 

- Click a patient in the left panel to open their triage view.
- To open a specific patient directly, add #pt1 through #pt5 to the end of the
  file's URL.
- Accept and Override record the clinician's decision. These records are kept
  only until the page is reloaded.


2. Files
triage.html        The interface. The Framingham probability is computed in the
                   browser from the L1 model's exported coefficients.
patients.js        The five simulated patients and the Framingham model's
                   coefficients (pre-generated).
build_patients.py  The script that generated patients.js. It is not needed to
                   run the demo.
README.txt         This file


3. Triage rule
Both models use the 0.333 classification threshold derived from the Project1
payoff matrix.

                     Framingham < 0.333    Framingham >= 0.333
    EKG >= 0.333     Priority              Priority
    EKG <  0.333     Standard              Priority

A patient is Standard only when both models are below threshold. Every other
patient is Priority. A patient whose EKG has not resulted is shown as
provisional Priority until it does.

Because Framingham and PhysioNet patients are not linked, no model can be trained
to fuse the two streams together. 


4. How the simulated patients were built
build_patients.py refits the Project1 L1 logistic regression with the same
features, split (random_state=1234) and penalty (C = 0.0788). The refit
reproduces the notebook's coefficients and test AUC exactly.

Each simulated patient is made of:
- A real Framingham test-set participant, drawn with a fixed random seed from
  either a high-risk pool (probability >= 0.40) or a low-risk pool
  (probability <= 0.20). Their age, sex, vital signs and risk factors come from
  that record. The vital signs were measured at a Framingham study exam, not at
  an ED triage.
- An EKG result. The intended method pairs each patient with a PTB-XL test-set
  EKG from someone of the same sex and within 3 years of age, scored by the CNN.
- Fictional details: the name, medical record number, arrival time and chief
  complaint text. Neither model uses them.

The five patients cover every cell of the triage grid, plus one patient whose
EKG is still pending.

NOTE: The EKG probabilities in this demo are placeholders, not CNN output. The
CNN's predictions are stored outside this repository, so build_patients.py used
fixed values instead (0.88 and 0.71 for patients with a high EKG result, 0.07
and 0.12 for those with a low one). The interface labels each of them
"Placeholder".

5. Regenerating the patients (optional)
Running build_patients.py requires Python with numpy, pandas and scikit-learn,
plus the Framingham teaching dataset at ../Project1/data.csv, which is not
included. To use real CNN output, place ptbxl_predictions.csv (saved by
project.ipynb) and ptbxl_database.csv (from PTB-XL) next to the script and run:
    python build_patients.py
