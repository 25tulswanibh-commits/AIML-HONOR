# Assignment 27 — Hospital 30-Day Readmission Risk & EHR Phenotyping Platform

**Domain:** Healthcare Analytics · **Marks:** 30 (6 per unit) · **Compendium estimate:** 5–7 hours

**Subject:** Advanced Python for Machine Learning (25CS03HT0301)

## Project overview

This project uses electronic health records (EHR) to demonstrate how machine learning and deep learning can estimate the probability of hospital readmission within 30 days of discharge. It also identifies medical conditions using ICD-10 diagnosis codes and analyzes patient comorbidities.

## Project objectives

- Predict hospital readmission risk using patient history, laboratory results and admission details.
- Identify medical conditions through ICD-10 phenotyping and simplified comorbidity scoring.
- Apply the concepts from all five syllabus units in a single Google Colab notebook.
- Compare traditional machine learning and deep learning models using a common patient-wise test split.
- Demonstrate efficient data processing, storage, visualization and distributed analytics.

## Dataset

The project uses 10,000 synthetic hospital encounters generated with Python, covering three simulated hospitals. The dataset includes patient identifiers, age, gender, admission and discharge dates, admission type, specialty, diagnosis codes, medications, glucose, creatinine, length of stay and previous admissions.

The target variable, `readmitted_30_days`, represents a simulated readmission outcome: 0 for no readmission and 1 for readmission within 30 days. No real patient records are used.

## Assignment requirements and implementation

| Unit | Requirement from the compendium | Project implementation |
|---|---|---|
| I · OOP, files, exceptions and Pandas | EHR ingestion classes, custom ICD-10 exception and GroupBy chains for Charlson/Elixhauser indices. | Encounter, DiagnosisICD10 and MedicationOrder classes; UnmappedICDCodeError; CSV handling, data cleaning, disease mapping, patient-wise aggregation and simplified comorbidity scores. |
| II · Patsy, statsmodels and scikit-learn | Specialty and admission-type contrasts, laboratory splines, Binomial GLM and calibrated HistGradientBoosting pipeline. | Patsy formulas, Binomial GLM odds ratios and p-values, patient-wise data splitting, categorical encoding, HistGradientBoostingClassifier and sigmoid probability calibration. |
| III · NumPy and Numba | Temporal decay using exponential broadcasting, irregular patient-slice aggregation and Numba vectorization. | NumPy exponential decay weights, broadcasting across 30-, 60- and 90-day periods, patient-wise reduceat aggregation, Numba vectorization, timing comparison and numerical verification. |
| IV · Structured arrays, storage and visualization | Compressed multi-hospital HDF5 storage, Numba Brier score and net-benefit calculation, calibration and comorbidity plots. | Structured NumPy records, hospital-wise HDF5 groups with GZIP compression, Numba-compiled evaluation functions and a four-panel visualization dashboard. |
| V · PySpark, wheel packaging and deep learning | Distributed ICD-10 phenotyping across millions of encounters, EHR auditor wheel and comparison of FastAI and PyTorch embedding models. | PySpark diagnosis mapping and execution-plan inspection, simplified two-million-row synthetic benchmark, EHR quality auditor packaged as a wheel, FastAI tabular learner and PyTorch entity-embedding neural network. |

Each unit carries 6 marks, for a total of 30 marks.

## Project workflow

1. Generate synthetic hospital data and save it as a CSV file.
2. Clean the data, map ICD-10 codes and calculate simplified comorbidity scores.
3. Train the statistical model and calibrated machine learning classifier.
4. Perform NumPy and Numba temporal decay calculations and patient-wise aggregation.
5. Store hospital records in HDF5 and generate evaluation plots.
6. Perform PySpark phenotyping, build the EHR auditor package and train the deep learning models.
7. Compare model performance and demonstrate a sample patient readmission prediction.

## Model comparison and evaluation

The project compares HistGradientBoosting, FastAI Tabular Learner and a PyTorch Entity Embedding Neural Network using accuracy and ROC-AUC on the same patient-wise test set. Additional evaluation includes a confusion matrix, classification report, Brier score, calibration curve and net-benefit decision curve. Actual scores are available in the executed notebook and generated model comparison CSV; no numerical results are assumed here.

## How to run

Open `Hospital_Readmission_Prediction.ipynb` in Google Colab, connect to a runtime and execute the notebook cells in order. The notebook includes library installation, dataset generation, all five units, model evaluation and final prediction. PySpark requires a working Java/Spark environment.

## Project files

| File | Description |
|---|---|
| Hospital_Readmission_Prediction.ipynb | Complete project notebook |
| README.md | Project documentation |
| requirements.txt | Python dependencies, if included |
| hospital_data.csv | Generated synthetic dataset |
| processed_hospital_data.csv | Cleaned data and comorbidity features |
| optimized_hospital_data.csv | Data with temporal decay features |
| patient_summary.csv and patient_decay_weights.csv | Patient-wise summaries |
| hospital_records.h5 | Compressed hospital records |
| model_comparison.csv and model_comparison.png | Model performance comparison |
| hospital_analysis_dashboard.png | Evaluation and visualization dashboard |
| readmission_model.pkl, fastai_readmission.pkl and pytorch_readmission.pth | Saved trained models |
| pytorch_preprocessing.pkl | PyTorch preprocessing objects |
| ehr_package/ | EHR auditor source and wheel package |

Generated files can be recreated by running the notebook.

## Important limitations

- The dataset and readmission outcomes are synthetic; randomly generated patient histories are not clinically consistent.
- Charlson and Elixhauser scoring uses simplified educational mappings rather than complete validated clinical definitions.
- The two-million-row Spark benchmark demonstrates simplified phenotype aggregation, not full-scale clinical EHR processing or distributed neural network training.
- The notebook focuses on assignment-specific requirements. Broader rubric extensions such as zero-copy stride views, memmap storage and parallel Numba kernels are not claimed as implemented.
- The predicted probabilities and risk categories are for academic demonstration only and are not suitable for clinical decisions.

## Conclusion

The Hospital 30-Day Readmission Risk and EHR Phenotyping Platform demonstrates the application of advanced Python, statistical analysis, machine learning, numerical optimization and distributed data processing to healthcare analytics. The project integrates concepts from all five syllabus units and compares three predictive models. It demonstrates an end-to-end readmission prediction workflow using synthetic electronic health records. Further work with validated clinical datasets and complete comorbidity definitions would be necessary before any real-world healthcare application.
