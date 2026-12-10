
# Loan Approval Classification Using Machine Learning and Ensemble Methods

### Predicting Loan Approvals to Improve Decision Speed, Consistency and Fairness

**Author:** Shah Tahsin  
**Domain:** Banking and Financial Services  
**Project:** Institute of Data — Data Science and Artificial Intelligence  
**Tools:** Python | Pandas | NumPy | Scikit-learn | Seaborn | Matplotlib | Google Colab

---

## 1. Executive Summary

Financial institutions process loan applications by examining multiple financial, demographic and credit-related variables. Manual assessment can be time-consuming, resource-intensive and subject to inconsistent decision-making.

This project investigates the application of supervised machine learning to historical loan approval classification.

Using 614 labelled loan applications, six classification models were developed and compared. The selected model was subsequently applied to a separate dataset of 367 unlabelled loan applications.

The project covers the complete analytical workflow, including data auditing, exploratory data analysis, statistical analysis, feature engineering, preprocessing, predictive modelling and model evaluation.

Particular attention was given to class imbalance, data leakage, model interpretability and the limitations of using historical approval decisions as predictive targets.

---

## 2. Business Problem

Financial institutions must assess loan applications accurately and consistently while managing operational costs and processing times.

Traditional assessment processes may encounter several challenges:

- High administrative workload associated with manual application screening.
- Inconsistent assessment of applicant characteristics.
- Incomplete financial and credit-related information.
- Difficulty identifying the variables associated with historical approval decisions.
- Potential bias towards the majority outcome in predictive classification.

The project investigates whether machine learning can support preliminary loan assessment and improve the consistency of historical approval classification.

The objective is to develop a decision-support framework rather than replace human lending decisions.

---

## 3. Business Objectives

| Objective | Analytical Approach |
|---|---|
| Understand historical lending decisions | Exploratory data analysis |
| Identify influential applicant characteristics | Correlation and feature importance analysis |
| Improve data quality | Missing value treatment and duplicate detection |
| Address class imbalance | Synthetic Minority Oversampling Technique (SMOTE) |
| Compare predictive approaches | Six supervised classification models |
| Identify a suitable predictive model | Balanced accuracy, ROC-AUC and classification metrics |
| Support preliminary application screening | Predictions on 367 external applications |
| Improve model transparency | Decision tree visualisation and feature importance |

---

## 4. Dataset Overview

The project uses two separate loan application datasets.

| Dataset | Observations | Columns | Purpose |
|---|---:|---:|---|
| Training Dataset | 614 | 13 | Model development and internal evaluation |
| External Testing Dataset | 367 | 12 | Prediction of unknown loan outcomes |
| Total | 981 | — | Overall analytical scope |

The training dataset contains historical loan approval outcomes.

The external testing dataset does not contain the target variable and is therefore reserved for final predictions.

### 4.1 Data Dictionary

| Variable | Description |
|---|---|
| Loan_ID | Unique loan application identifier |
| Gender | Applicant gender |
| Married | Marital status |
| Dependents | Number of dependents |
| Education | Educational qualification |
| Self_Employed | Self-employment status |
| ApplicantIncome | Applicant income |
| CoapplicantIncome | Co-applicant income |
| LoanAmount | Requested loan amount |
| Loan_Amount_Term | Loan repayment term |
| Credit_History | Credit history indicator |
| Property_Area | Property location category |
| Loan_Status | Historical loan approval decision |

### 4.2 Target Variable

The project addresses a binary classification problem.

| Loan Status | Encoded Value |
|---|---:|
| Approved (Y) | 1 |
| Rejected (N) | 0 |

Loan_Status represents historical approval decisions rather than actual repayment or default outcomes.

---

## 5. Technical Architecture

The following workflow was implemented in the reconstructed notebook:

    Raw Loan Application Data
                |
                v
         Data Import
                |
                v
       Data Quality Audit
                |
                v
     Exploratory Data Analysis
                |
                v
       Statistical Analysis
                |
                v
       Feature Engineering
                |
                v
        Train-Test Split
                |
                v
       Missing Value Treatment
                |
                v
        Feature Scaling
                |
                v
      Class Imbalance Treatment
                |
                v
    Classification & Ensemble Models
                |
                v
        Model Evaluation
                |
                v
        Model Selection
                |
                v
      External Loan Predictions
                |
                v
      Business Recommendations

---

## 6. Data Auditing and Quality Assessment

The initial data audit examined the structural integrity and completeness of both datasets.

The following assessments were performed:

- Dataset dimensions.
- Column names and data types.
- Descriptive statistics.
- Missing value counts.
- Missing value percentages.
- Duplicate record detection.
- Duplicate loan identifier detection.
- Categorical variable frequencies.
- Numerical variable inspection.
- Target variable distribution.

### Business Value

Reliable predictive modelling requires consistent and complete input data.

Identifying data quality issues before model development reduces the likelihood of distorted statistical relationships and unreliable predictions.

---

## 7. Exploratory Data Analysis

Exploratory data analysis examined the relationship between applicant characteristics and historical loan approval decisions.

| Analysis | Visualisation | Business Question |
|---|---|---|
| Credit History | Countplot and cross-tabulation | How is credit history associated with approval? |
| Applicant Income | Boxplot and descriptive statistics | Do approved applicants have different income distributions? |
| Loan Amount | Boxplot and descriptive statistics | Are larger loan requests associated with rejection? |
| Property Area | Countplot and cross-tabulation | Do approval rates differ across property locations? |
| Education | Countplot and cross-tabulation | Are educational qualifications associated with approval? |
| Self-Employment | Countplot and cross-tabulation | Does historical approval differ by employment status? |
| Gender | Countplot and cross-tabulation | Are there differences in historical approval rates? |
| Marital Status | Countplot and cross-tabulation | Are approval decisions associated with marital status? |
| Dependents | Countplot and cross-tabulation | Does household dependency relate to approval outcomes? |

Approval and rejection percentages were calculated within categorical groups to account for differences in application volumes.

Demographic comparisons were included to investigate historical disparities, not to establish justification for discriminatory lending practices.

---

## 8. Statistical Analysis

### 8.1 Descriptive Statistics

The following statistical measures were calculated:

- Mean
- Median
- Standard deviation
- Minimum and maximum
- First and third quartiles
- Observation count

These measures provide an understanding of financial distributions and applicant characteristics.

### 8.2 Skewness Analysis

Skewness was calculated to examine the asymmetry of numerical distributions.

Financial variables such as applicant income and loan amount were examined for extreme values and asymmetric distributions.

This analysis supported the selection of appropriate missing-value imputation methods.

### 8.3 Distribution Analysis

Histograms were used to examine:

- Applicant income.
- Co-applicant income.
- Requested loan amounts.

The analysis investigated concentration, dispersion and unusually large financial observations.

### 8.4 Outlier Detection

The Interquartile Range (IQR) method was applied to identify potential outliers.

    IQR = Q3 - Q1

    Lower Bound = Q1 - (1.5 × IQR)
    Upper Bound = Q3 + (1.5 × IQR)

Potential outliers were visualised using boxplots.

Outliers were not automatically removed because unusually large financial observations may represent legitimate applicants rather than erroneous data.

### 8.5 Correlation Analysis

Pearson correlation coefficients were calculated and visualised using a correlation heatmap.

The analysis examined:

- Relationships between numerical financial variables.
- Associations between financial characteristics and loan status.
- Potential relationships between predictive features.

Correlation was interpreted as statistical association rather than causation.

---

## 9. Feature Engineering

### 9.1 Identifier Removal

Loan_ID was excluded from predictive features because it identifies individual applications rather than providing meaningful predictive information.

External loan identifiers were preserved for the final prediction output.

### 9.2 Binary Encoding

Binary categorical variables were converted into numerical representations.

| Variable | Encoding |
|---|---|
| Gender | Male = 1, Female = 0 |
| Married | Yes = 1, No = 0 |
| Education | Graduate = 1, Not Graduate = 0 |
| Self_Employed | Yes = 1, No = 0 |
| Loan_Status | Approved = 1, Rejected = 0 |

### 9.3 Dependents Encoding

The category "3+" was represented numerically as 3.

This represents an approximation because the precise number of dependents is unavailable.

### 9.4 One-Hot Encoding

Property_Area was transformed into separate binary features:

- Property_Area_Rural
- Property_Area_Semiurban
- Property_Area_Urban

One-hot encoding prevents the introduction of an artificial numerical ranking between geographical categories.

### 9.5 Feature Alignment

Training and external testing datasets were aligned to ensure consistent feature names and ordering.

Original datasets were preserved using separate working copies.

---

## 10. Data Preprocessing

### 10.1 Train-Test Split

The labelled dataset was divided using an 80:20 stratified train-test split.

| Dataset | Observations | Purpose |
|---|---:|---|
| Internal Training Set | 491 | Model development |
| Internal Testing Set | 123 | Model evaluation and comparison |
| External Testing Set | 367 | Final predictions |

Stratification was used to preserve the original target class proportions.

### 10.2 Missing Value Imputation

Missing categorical and discrete values were replaced using the mode.

Missing loan amounts were replaced using the median.

| Variable | Imputation Method |
|---|---|
| Gender | Mode |
| Married | Mode |
| Dependents | Mode |
| Self_Employed | Mode |
| Loan_Amount_Term | Mode |
| Credit_History | Mode |
| LoanAmount | Median |

Imputation parameters were calculated exclusively from the internal training dataset and subsequently applied to both testing datasets.

This prevents testing observations from influencing the fitted imputation parameters.

### 10.3 Feature Scaling

StandardScaler was used to standardise predictive features.

    Z = (X - Mean) / Standard Deviation

Scaling parameters were learned exclusively from the internal training dataset.

The same fitted scaler was applied to the internal and external testing datasets.

### 10.4 Class Imbalance Treatment

Synthetic Minority Oversampling Technique (SMOTE) was applied to the internal training dataset.

SMOTE generates synthetic minority-class observations to improve class representation during model training.

Neither the internal testing dataset nor the external testing dataset was oversampled.

Stacking was trained on the original, non-oversampled training observations to avoid cross-validation over an already oversampled dataset.

Standard SMOTE can generate fractional values for numerically encoded categorical variables. This remains a methodological limitation.

---

## 11. Machine Learning Models

Six supervised classification models were implemented and evaluated.

### 11.1 Logistic Regression

An interpretable classification model that estimates the probability of loan approval.

**Purpose:**

- Establish a comparatively simple classification model.
- Examine predictive relationships between applicant characteristics and loan outcomes.
- Provide a benchmark against more complex ensemble methods.

### 11.2 Decision Tree

A tree-based classification algorithm that develops decision rules through recursive feature splitting.

**Configuration:**

- Maximum depth: 5
- Random state: 42

**Purpose:**

- Capture nonlinear relationships.
- Examine classification rules.
- Improve model interpretability through tree visualisation.

### 11.3 Random Forest

An ensemble algorithm combining multiple decision trees.

**Configuration:**

- Number of estimators: 200
- Maximum depth: 10
- Random state: 42

**Purpose:**

- Reduce variance associated with individual decision trees.
- Capture complex relationships between variables.
- Calculate feature importance.

### 11.4 Gradient Boosting

A sequential ensemble method in which successive learners attempt to reduce the errors of the existing ensemble.

**Configuration:**

- Number of estimators: 200
- Learning rate: 0.05
- Maximum depth: 4
- Random state: 42

**Purpose:**

- Investigate whether sequential learning improves classification performance.
- Capture complex predictive relationships.

### 11.5 AdaBoost

An adaptive ensemble algorithm that increases emphasis on incorrectly classified observations.

**Configuration:**

- Number of estimators: 200
- Learning rate: 0.5
- Random state: 42

**Purpose:**

- Improve classification of difficult observations.
- Compare adaptive boosting against alternative ensemble methods.

### 11.6 Stacking Classification

Stacking combines predictions from multiple machine learning algorithms through a meta-learner.

**Base Learners:**

- Random Forest — 100 estimators.
- Gradient Boosting — 100 estimators.

**Meta-Learner:**

- Logistic Regression.

**Configuration:**

- Five-fold internal cross-validation.

**Architecture:**

    Applicant Features
          |
          +-----------------------+
          |                       |
    Random Forest         Gradient Boosting
          |                       |
          +-----------+-----------+
                      |
             Logistic Regression
                (Meta-Learner)
                      |
               Final Prediction

**Purpose:**

- Investigate whether combining different models improves predictive performance.
- Compare the value of additional model complexity against simpler classification approaches.

---

## 12. Model Evaluation

All six models were evaluated against the same internal testing observations.

Multiple statistical metrics were calculated to provide a comprehensive comparison.

| Evaluation Metric | Purpose |
|---|---|
| Training Accuracy | Measures performance on original training observations |
| Testing Accuracy | Measures correct classifications on internal testing observations |
| Accuracy Gap | Identifies potential overfitting |
| Balanced Accuracy | Measures average recall across both classes |
| Precision | Measures correctness of predicted approvals |
| Recall | Measures correctly identified historical approvals |
| Rejection Recall | Measures correctly identified historical rejections |
| F1 Score | Balances precision and recall |
| ROC-AUC | Measures discriminatory ability across classification thresholds |
| Confusion Matrix | Identifies correct and incorrect classifications |

### 12.1 Majority-Class Baseline

A majority-class accuracy benchmark was calculated.

This establishes the accuracy obtainable by predicting the most frequently occurring class for every observation.

Predictive models were compared against this benchmark to assess whether they provide additional predictive value.

### 12.2 Overfitting Assessment

Training and testing accuracy were compared to identify potential overfitting.

    Accuracy Gap = Training Accuracy - Testing Accuracy

A large positive accuracy gap may indicate that a model performs substantially better on training observations than on unseen observations.

### 12.3 Confusion Matrix Analysis

Confusion matrices were generated for all six models.

| Outcome | Interpretation |
|---|---|
| True Positive | Historical approval correctly predicted |
| True Negative | Historical rejection correctly predicted |
| False Positive | Historical rejection incorrectly predicted as approval |
| False Negative | Historical approval incorrectly predicted as rejection |

These outcomes represent agreement with historical lending decisions, not actual repayment risk.

### 12.4 ROC Curve Analysis

Receiver Operating Characteristic curves were generated for all six classification models.

ROC-AUC was used to compare the models' ability to distinguish between historical approvals and rejections across different classification thresholds.

### 12.5 Model Performance Visualisation

Three consolidated visual comparisons were developed:

1. Training accuracy versus testing accuracy.
2. Precision, recall, F1 Score and ROC-AUC.
3. Balanced accuracy and rejection recall.

---

## 13. Model Selection

Balanced Accuracy was selected as the primary model-ranking criterion because the historical approval dataset contains unequal class proportions.

    Balanced Accuracy = (Approval Recall + Rejection Recall) / 2

This approach assigns equal importance to correctly identifying both classes.

The selected model is retrieved dynamically from the consolidated evaluation results.

ROC-AUC, conventional accuracy, interpretability and model complexity remain important secondary considerations.

A more complex ensemble model is not automatically preferable to Logistic Regression.

Where predictive performance is comparable, a simpler model may offer advantages in transparency, computational efficiency and operational maintenance.

Final numerical performance results are generated within the reconstructed notebook.

---

## 14. External Loan Approval Predictions

The selected classification model was applied to 367 external loan applications.

The final prediction dataset contains:

| Output Column | Description |
|---|---|
| Loan_ID | Original application identifier |
| Loan_Status | Predicted approval or rejection |
| Approval_Probability | Model-estimated approval probability |

Predictions were converted back into the original Y and N categories and exported as:

    loan_predictions.csv

The external dataset does not contain actual approval outcomes. Consequently, external prediction accuracy cannot be independently calculated.

---

## 15. Commercial Value and Business Benefits

The project demonstrates how predictive analytics could support financial institutions in improving preliminary application assessment.

| Analytical Capability | Business Application | Potential Commercial Benefit |
|---|---|---|
| Automated classification | Preliminary application screening | Reduced manual screening workload |
| Approval probability estimation | Application prioritisation | More efficient allocation of assessment resources |
| Statistical analysis | Applicant characteristic assessment | Improved understanding of lending patterns |
| Missing value auditing | Application data collection | Reduced information gaps and rework |
| Feature importance | Predictive driver identification | Improved model transparency |
| Class imbalance treatment | Recognition of minority outcomes | Reduced excessive reliance on majority predictions |
| Model comparison | Selection of suitable predictive methods | Better alignment between accuracy and operational requirements |
| Overfitting assessment | Model reliability assessment | Reduced dependence on models that memorise training observations |
| Demographic analysis | Historical disparity investigation | Support for fairness assessment |
| Exportable predictions | Integration with analytical workflows | Improved reporting and decision-support capability |

These benefits represent potential operational applications.

Actual reductions in costs, processing time or financial losses were not measured in this project.

---

## 16. Business Recommendations

### 16.1 Introduce Predictive Decision Support

Investigate the use of machine learning for preliminary loan application assessment while retaining human oversight.

### 16.2 Improve Application Data Quality

Strengthen the collection and verification of financial and credit-related information.

Reducing missing information may improve model reliability and reduce dependence on estimated replacement values.

### 16.3 Investigate Credit History

Examine the relationship between credit history and historical approval decisions.

Additional repayment and default information would be necessary to determine its relationship with actual lending risk.

### 16.4 Balance Accuracy and Interpretability

Select predictive models based on both statistical performance and operational requirements.

Where performance is comparable, simpler models may be preferable because their decisions are easier to understand and maintain.

### 16.5 Establish Model Monitoring

Monitor classification performance, class distribution and changes in applicant characteristics over time.

### 16.6 Conduct Fairness Assessment

Evaluate predictive performance across relevant demographic groups before considering operational deployment.

The inclusion of demographic variables in experimental models does not establish their suitability for production lending decisions.

### 16.7 Measure Commercial Performance

Conduct a controlled operational assessment to determine whether predictive decision support can reduce:

- Application processing time.
- Manual assessment workload.
- Administrative rework.
- Cost per processed application.

---

## 17. Project Improvements

The reconstructed project introduces several methodological and structural improvements.

| Improvement | Purpose |
|---|---|
| Structured analytical listings | Improves readability and reproducibility |
| Separate working datasets | Preserves original data |
| Expanded data auditing | Improves data quality assessment |
| Expanded exploratory analysis | Strengthens business interpretation |
| Train-test split before imputation | Reduces data leakage |
| Training-only scaling parameters | Preserves testing independence |
| Training-only SMOTE | Prevents contamination of external testing observations |
| One-hot encoding | Avoids artificial geographical rankings |
| Feature alignment | Ensures consistent predictive inputs |
| Majority-class baseline | Establishes a meaningful comparison benchmark |
| Balanced accuracy | Accounts for unequal class representation |
| Rejection recall | Evaluates minority-class performance |
| Consistent model evaluation | Supports comparison across six models |
| Dynamic model selection | Avoids hardcoding the selected model |
| External prediction export | Produces reusable analytical output |

The reconstruction prioritises methodological consistency, familiar Python coding patterns and independently understandable implementation.

---

## 18. Project Limitations

- The labelled dataset contains only 614 historical loan applications.
- Historical loan approval decisions are not equivalent to actual creditworthiness.
- Actual repayment and default outcomes are unavailable.
- Missing value imputation introduces estimation uncertainty.
- SMOTE-generated observations may not fully represent real applicants.
- Standard SMOTE may generate fractional values for encoded categorical features.
- Stacking uses a different class-balancing strategy from the other models.
- Preprocessing is not independently fitted within every internal stacking cross-validation fold.
- Model selection and performance comparison use the same internal testing dataset.
- External testing observations do not contain actual approval outcomes.
- Estimated approval probabilities have not been independently calibrated.
- Historical lending decisions may contain demographic biases.
- Operational cost savings and processing-time improvements have not been measured.

The project is an experimental analytical framework rather than a validated production lending system.

---

## 19. Future Improvements

Further development could include:

- Larger and more representative lending datasets.
- Actual repayment and loan default outcomes.
- Independent external model validation.
- Preprocessing pipelines within cross-validation folds.
- Categorical-aware oversampling techniques.
- Hyperparameter optimisation.
- Classification threshold optimisation.
- Probability calibration.
- Demographic fairness evaluation.
- Feature selection and model explainability.
- Operational cost-benefit assessment.
- Model monitoring and performance drift detection.

---

## 20. Technologies Used

| Technology | Application |
|---|---|
| Python | Core analytical programming |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | Machine learning and model evaluation |
| Imbalanced-learn | Class imbalance treatment using SMOTE |
| Google Colab | Notebook development and execution |
| Google Drive | Dataset and prediction storage |
| GitHub | Project documentation and version control |

---

## 21. Skills Demonstrated

### Business Analysis

- Business problem definition.
- Analytical objective development.
- Business recommendation formulation.
- Commercial value assessment.
- Decision-support analysis.
- Stakeholder-oriented reporting.

### Data Analysis

- Exploratory data analysis.
- Data quality assessment.
- Statistical distribution analysis.
- Correlation analysis.
- Outlier detection.
- Data visualisation.
- Feature engineering.

### Data Science

- Supervised machine learning.
- Binary classification.
- Ensemble learning.
- Data preprocessing.
- Class imbalance treatment.
- Model evaluation.
- Overfitting assessment.
- ROC-AUC analysis.
- Feature importance analysis.
- Predictive model selection.

---

## 22. Reproducibility

To reproduce the project:

1. Clone or download the repository.
2. Open the project notebook using Google Colab or Jupyter Notebook.
3. Ensure the training and testing datasets are available.
4. Update the dataset paths according to the working environment.
5. Install any required Python libraries.
6. Execute the notebook sequentially from Listing 1 to Listing 10.
7. Review the calculated model evaluation results.
8. Retrieve the exported loan_predictions.csv file.

---

## 23. Conclusion

This project demonstrates the application of supervised machine learning and ensemble methods to historical loan approval classification.

A structured analytical workflow was developed using 614 labelled loan applications, incorporating data quality assessment, exploratory analysis, statistical analysis, feature engineering and predictive modelling.

Six classification algorithms were compared using multiple evaluation metrics. The selected model was subsequently applied to 367 unlabelled loan applications.

The project demonstrates the potential of predictive analytics to support preliminary application assessment, improve understanding of historical lending decisions and assist financial institutions in evaluating alternative decision-support methods.

Further validation, fairness assessment and operational testing are required before real-world implementation.

---

## Author

**Shah Tahsin**

Business Analysis | Data Analytics | Business Intelligence | Machine Learning

**GitHub:** https://github.com/shababtahsin

---

*This project was developed for educational and portfolio purposes. It is not intended to make real-world lending decisions.*
