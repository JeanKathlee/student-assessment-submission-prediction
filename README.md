# Student Assessment Submission Prediction

An academic machine-learning project that examines whether student assessments will be submitted **on time** or **late / not submitted**, using student profiles, learning-platform activity, and previous assessment behavior.

The goal is to explore signals that could help educators identify students who may need reminders or additional support. This repository contains a research notebook, not a deployed prediction service or an LLM application.

[View the notebook](student_assessment_submission_prediction.ipynb)

## Tools

Python, pandas, NumPy, scikit-learn, imbalanced-learn, Matplotlib, Seaborn, and Jupyter / Google Colab.

## What the notebook does

- Cleans and joins student, registration, assessment, and submission records.
- Constructs expected assessment records so missing submissions can be included in the target.
- Aggregates learning-platform activity from course days 0-27, reading the large activity file in chunks.
- Engineers features such as prior submission count, lateness rate, average score, and average submission delay.
- Uses preprocessing pipelines for missing values, numeric scaling, categorical encoding, and feature selection.
- Compares **Logistic Regression**, **Linear SVM**, and **Decision Tree** classifiers.
- Tests different feature sets, training-data sizes, train/test ratios, and training-only SMOTE augmentation.
- Evaluates accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, and feature importance.

The target is `assessment_submission_behavior`: **0 = on time**, **1 = late or missed**. It is an assessment-level prediction, not a final-course-result prediction.

## Recorded results

The committed notebook's saved outputs contain **7,082 assessment records from 954 unique students**. The code samples up to 50 student registrations per module presentation, rather than training on the entire source dataset.

On the common student-grouped 80:20 split, Logistic Regression with the **Full + History** feature set recorded:

- Accuracy: **83.26%**
- Precision: **0.8584**
- Recall: **0.6964**
- F1-score: **0.7689**
- ROC-AUC: **0.8699**

Precision, recall, F1-score, and ROC-AUC above refer to the late-or-missed class. The split keeps each student entirely in training or testing; its saved output reports zero overlapping students.

The highest recorded F1-score across the tested conditions was **0.7863**, with **84.72% accuracy**, for Logistic Regression on a separate 90:10 split. Because that uses a different holdout, it is not an apples-to-apples improvement over the 80:20 result or a fresh independent validation after model selection.

Historical assessment features improved the recorded results, while SMOTE did not improve F1-score in these experiments. These numbers are taken from the saved notebook outputs; they have not been independently rerun as part of repository documentation.

## Dataset and attribution

This project uses the **Open University Learning Analytics Dataset (OULAD)** by **Jakub Kuzilek, Martin Hlosta, and Zdenek Zdrahal**.

- [Open University dataset page](https://research.stem.open.ac.uk/ouanalyse/dataset/)
- [UCI dataset download and documentation](https://doi.org/10.24432/C5KK69)
- [Dataset paper: Open University Learning Analytics dataset (2017)](https://doi.org/10.1038/sdata.2017.171)
- Dataset license: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

**The raw dataset is not included in this repository.** Download and extract the original CSV files from the sources above. Keep the dataset's attribution and license when sharing it or derived data. Its license does not automatically license this repository's code.

The notebook requires these five files:

- `studentInfo.csv`
- `assessments.csv`
- `studentAssessment.csv`
- `studentRegistration.csv`
- `studentVle.csv`

Use the original filenames. The loader also accepts certain duplicate-download names such as `studentInfo(2).csv`; if several accepted versions are present, the loader selects the first matching name. Keep only one intended version of each dataset to avoid ambiguity.

## Run locally

1. Clone this repository and change into its directory.
2. Create and activate a Python virtual environment if desired.
3. Install the notebook's dependencies:

   ```bash
   python -m pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn jupyterlab
   ```

4. Put the five extracted CSV files in the repository directory alongside the notebook.
5. Start JupyterLab from that directory:

   ```bash
   python -m jupyterlab
   ```

6. Open `student_assessment_submission_prediction.ipynb` and run all cells from top to bottom.

The notebook uses `/content` when that directory exists; otherwise it uses the kernel's current working directory. If your data is elsewhere, change `DATA_DIR` in the first code cell to your dataset folder. Installing dependencies alone does not download the CSV files.

The original Python and package versions were not recorded in the notebook metadata, so the installation command is a setup starting point, not a pinned reproduction environment. The code uses modern scikit-learn APIs, including `OneHotEncoder(sparse_output=True)` and `LinearSVC(dual='auto')`.

## Run in Google Colab

1. Open or upload the notebook in Google Colab.
2. Install any missing dependencies, including `imbalanced-learn`, using a setup cell.
3. Upload or extract the five CSV files into `/content`, or set `DATA_DIR` to a mounted Google Drive folder.
4. Run the notebook cells in order.

`studentVle.csv` is a large file. Chunked loading reduces memory pressure, but the complete run may still take time and require substantial memory. GitHub can display the saved notebook without the dataset; executing it requires the CSV files.

## Limitations and responsible use

- This is an academic experiment on historical distance-learning data, not a validated production intervention system.
- Student-grouped splitting prevents student overlap, but does not by itself guarantee temporal validity. Activity through day 27 may be unavailable for assessments due earlier, and prior grades or late submissions may only become observable later. A deployment needs an explicit prediction cutoff and time-aware feature reconstruction.
- The experiments reuse holdouts for comparison and selection. Repeated conditions are not independent statistical trials; a separate final test or nested validation would strengthen the evidence.
- SMOTE after one-hot encoding can create fractional categorical representations. Package versions are not pinned, and no cross-institution or fairness validation is provided.
- Predictions indicate associations, not causes. They should support human review and student assistance, not automatic punitive decisions.
