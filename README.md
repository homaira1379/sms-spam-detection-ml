# SMS Spam Detection Using Machine Learning

A machine learning project for classifying SMS messages as legitimate (ham) or spam using Python, natural language processing, and scikit-learn.

## 1. Project Overview

The objective of this project is to develop and evaluate a machine learning system capable of detecting unwanted SMS messages.

The project covers the machine learning workflow, including data exploration, preprocessing, feature extraction, model training, hyperparameter tuning, error analysis, final evaluation, and interactive prediction.

Rather than focusing only on accuracy, the project investigates precision, recall, F1 score, and the generalization performance of different classification models.

## 2. Project Objectives

- Explore and preprocess SMS text data.
- Convert text messages into numerical features using TF-IDF.
- Train and compare three machine learning classifiers.
- Optimize the selected model through hyperparameter tuning.
- Investigate misclassified messages.
- Evaluate the final model on a separate test dataset.
- Develop an interactive SMS prediction system.
- Verify prediction functionality through automated testing.

## 3. Technologies Used

- Python 3.10.11
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- SciPy
- Unittest
- Git and GitHub


## 4. Dataset and Preprocessing

### Dataset Source

This project uses the SMS Spam Collection v.1 dataset, available through the UCI Machine Learning Repository.

The dataset contains SMS messages labelled as either ham or spam and is widely used in research on spam detection and text classification.

- **Dataset:** SMS Spam Collection
- **Authors:** Tiago Agostinho de Almeida and José María Gómez Hidalgo
- **Source:** UCI Machine Learning Repository
- **Publication Year:** 2011
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Dataset DOI:** https://doi.org/10.24432/C5CC84

[Download the SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

### Dataset Setup

To reproduce the experiments:

1. Download the dataset from the UCI Machine Learning Repository.
2. Extract the downloaded ZIP archive.
3. Place the `SMSSpamCollection` file inside the `data/` directory.
4. Retain the original dataset documentation for attribution and licensing information.

The required input file path is:

`data/SMSSpamCollection`

### Data Preprocessing

The preprocessing stage includes:

- Checking and removing missing values.
- Removing unnecessary whitespace.
- Removing empty messages.
- Removing duplicate records.
- Removing identical messages with conflicting labels.
- Converting categorical labels into numerical values.

### Label Encoding

| Label | Numerical Value |
|-------|-----------------|
| Ham   | 0               |
| Spam  | 1               |

### Dataset Splitting and Feature Extraction

The cleaned dataset is divided into three non-overlapping subsets:

| Dataset | Proportion | Purpose |
| --- | --- | --- |
| Training | 70% | Model training |
| Validation | 15% | Model comparison and hyperparameter tuning |
| Test | 15% | Final performance evaluation |

Stratified sampling is used to preserve class proportions across the subsets. A fixed random seed of 42 ensures reproducible dataset splitting.

TF-IDF (Term Frequency-Inverse Document Frequency) is used to transform text messages into numerical feature vectors suitable for machine learning algorithms.

To prevent data leakage during feature extraction, the TF-IDF vectorizer is fitted exclusively on the training dataset. The validation and test datasets are transformed using the fitted vectorizer without refitting.

The fitted vectorizer is saved using Joblib and reused during final model evaluation and prediction.

### Academic References

Almeida, T., & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository.  
https://doi.org/10.24432/C5CC84

Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. In *Proceedings of the 11th ACM Symposium on Document Engineering* (pp. 259–262).  
https://doi.org/10.1145/2034691.2034742

### Dataset Attribution and Licensing

The original dataset remains the intellectual property of its respective copyright holders. The dataset license is separate from the software license provided in this project's LICENSE file.

## 5. Machine Learning Workflow

```mermaid
flowchart TD
    A[SMS Dataset] --> B[Data Exploration]
    B --> C[Data Preprocessing]
    C --> D[Dataset Splitting]
    D --> E[TF-IDF Feature Extraction]
    E --> F[Model Training]
    F --> G[Model Comparison]
    G --> H[Hyperparameter Tuning]
    H --> I[Validation Error Analysis]
    I --> J[Final Test Evaluation]
    J --> K[Interactive Prediction]
    K --> L[Automated Testing]
```

## 6. Baseline Model Comparison

Three supervised machine learning algorithms were evaluated:

- Linear Support Vector Machine (Linear SVM)
- Naive Bayes
- Logistic Regression

### Validation Results

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|---------:|----------:|-------:|---------:|
| Linear SVM | 98.4% | 96.7% | 90.7% | 93.6% |
| Naive Bayes | 96.6% | 100.0% | 73.2% | 84.5% |
| Logistic Regression | 96.3% | 100.0% | 70.1% | 82.4% |

![Baseline Model Comparison](results/figures/01_model_performance_comparison.png)

Linear SVM was selected because it achieved the highest validation F1 score and provided a better balance between precision and recall.

Although Naive Bayes and Logistic Regression achieved perfect precision on the validation set, their lower recall indicates that they failed to identify a larger proportion of spam messages.

## 7. Hyperparameter Tuning

The regularization parameter C of the Linear SVM model was investigated to improve its validation performance.

The best tested parameter was:

**C = 0.5**

![Hyperparameter Tuning](results/figures/02_hyperparameter_tuning.png)

A very small value of C resulted in poor spam classification performance. Larger values increased training performance but did not necessarily improve validation performance.

### Training and Validation Performance

![Training vs Validation](results/figures/03_training_vs_validation_f1.png)

The increasing difference between training and validation F1 scores at higher values of C suggests a greater risk of overfitting.

### Baseline vs. Tuned Model

| Metric | Baseline SVM | Tuned SVM |
|--------|-------------:|----------:|
| Accuracy | 98.4% | 98.7% |
| Precision | 96.7% | 98.9% |
| Recall | 90.7% | 90.7% |
| F1 Score | 93.6% | 94.6% |

![Baseline vs Tuned SVM](results/figures/04_baseline_vs_tuned_svm.png)

Hyperparameter tuning improved validation precision and F1 score while maintaining recall.

## 8. Final Test Evaluation

The tuned Linear SVM model was evaluated on a test dataset containing 774 SMS messages.

| Metric | Test Result |
|--------|------------:|
| Accuracy | 98.45% |
| Precision | 97.73% |
| Recall | 89.58% |
| F1 Score | 93.48% |
| Correct Predictions | 762 |
| Incorrect Predictions | 12 |

Precision, recall, and F1 score refer to the spam class.

![Final Test Performance](results/figures/05_final_test_performance.png)

### Confusion Matrix

![Test Confusion Matrix](results/test_confusion_matrix.png)

| Actual / Predicted | Ham | Spam |
|--------------------|----:|-----:|
| Ham | 676 | 2 |
| Spam | 10 | 86 |

The final model correctly classified 676 legitimate messages and 86 spam messages.

Two legitimate messages were incorrectly classified as spam, while ten spam messages were incorrectly classified as legitimate.

## 9. Error Analysis

Misclassified messages were examined to better understand the limitations of the models.

The final test results show that false negatives are more frequent than false positives.

Although the model achieves high overall accuracy, approximately 10.42% of actual spam messages remain undetected.

Error analysis results and prediction records are generated locally in the results directory.

## 10. Repository Structure

The following tree describes the local project structure, including directories and outputs generated when the workflow is run. Not all generated files are tracked in Git.

```text
sms-spam-detection-ml/
├── data/
├── logs/
├── models/
├── notebooks/
├── results/
│   ├── figures/
│   ├── model_comparison.csv
│   ├── hyperparameter_tuning.csv
│   ├── final_test_metrics.csv
│   ├── validation_errors.csv
│   ├── test_errors.csv
│   └── test_confusion_matrix.png
├── src/
│   ├── data_exploration.py
│   ├── preprocessing.py
│   ├── split_data.py
│   ├── feature_extraction.py
│   ├── train_models.py
│   ├── hyperparameter_tuning.py
│   ├── error_analysis.py
│   ├── evaluate_model.py
│   ├── predict.py
│   └── visualize_results.py
├── tests/
│   └── test_predict.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## 11. Installation

The project was developed using Python 3.10.11. Use this version to reproduce the original environment. Dependency versions are pinned in `requirements.txt`.

Clone the repository and enter the project directory:

```bash
git clone https://github.com/homaira1379/sms-spam-detection-ml.git
cd sms-spam-detection-ml
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## 12. Running the Machine Learning Workflow

From the project root directory, with the dataset available in its required location, run the following scripts in order:

```bash
python src/data_exploration.py
python src/preprocessing.py
python src/split_data.py
python src/feature_extraction.py
python src/train_models.py
python src/hyperparameter_tuning.py
python src/error_analysis.py
python src/evaluate_model.py
python src/visualize_results.py
```

The generated models, evaluation results, and visualizations are saved in their corresponding project directories.

## 13. Interactive SMS Prediction

After generating the trained model and TF-IDF vectorizer, run:

```bash
python src/predict.py
```

Example spam prediction:

```text
Enter an SMS message: URGENT! Claim your free reward by texting WIN now.
Prediction: SPAM
Warning: Potential spam message.
```

Example legitimate message:

```text
Enter an SMS message: Your verification code is 482913.
Prediction: HAM
Message classified as legitimate.
```

The system also validates empty input and allows users to exit by typing `exit`.

## 14. Automated Testing

The prediction system was tested using Python's unittest framework.

Run the tests using:

```bash
python -m unittest discover -s tests -v
```

| Test Case | Result |
|-----------|--------|
| Model loading | Passed |
| Vectorizer loading | Passed |
| Ham prediction | Passed |
| Spam prediction | Passed |
| Empty input | Passed |
| Whitespace input | Passed |
| Prediction format | Passed |
| Prediction consistency | Passed |

**Test result: 8 out of 8 tests passed.**

## 15. Limitations

- The evaluation uses a single fixed train/validation/test split; results may vary with different splits.
- The dataset dates from 2011 and may not represent current spam campaigns.

- The dataset is imbalanced, with more legitimate messages than spam messages.
- TF-IDF primarily represents statistical word patterns rather than contextual meaning.
- The model does not detect every spam message.
- Performance on new spam campaigns and multilingual messages has not been established.
- High test accuracy does not guarantee equivalent performance in real-world deployment.

## 16. Future Improvements

- Investigate class weighting and other imbalance-handling techniques.
- Compare word-level and character-level TF-IDF features.
- Explore cross-validation for more robust model selection.
- Evaluate transformer-based language models.
- Investigate multilingual spam detection.
- Develop a web-based prediction interface.

## 17. Conclusion

This project demonstrates a practical application of natural language processing and supervised machine learning to SMS spam classification.

Among the evaluated baseline models, Linear SVM achieved the strongest validation F1 score. Hyperparameter tuning further improved its validation performance.

The final tuned model achieved 98.45% accuracy and a spam-class F1 score of 93.48% on the test dataset.

The results highlight the importance of model comparison, regularization, error analysis, and evaluation beyond accuracy alone.

## 18. Author

**Homaira Yousufi**

Computer Engineering and Software graduate with an interest in Artificial Intelligence, Machine Learning, Data Science, and Natural Language Processing.

GitHub: [homaira1379](https://github.com/homaira1379)

## 19. License

The project software is distributed under the MIT License. See the [LICENSE](LICENSE) file for details. The dataset is licensed separately as described in Section 4.
