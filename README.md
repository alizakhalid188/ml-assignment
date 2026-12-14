 Titanic Survival Prediction Using Multi-Model Ensemble Learning

1. Project Overview

This project focuses on classifying Titanic passengers based on whether they survived the Titanic disaster or not.

The main objective is to handle noisy real-world data, apply different preprocessing techniques, train multiple machine learning models, and compare their performance using ensemble learning.

The project uses the Titanic dataset and implements three supervised machine learning algorithms along with ensemble techniques to improve classification performance.

 2. Objectives

- Clean and preprocess noisy data.
- Handle missing values and outliers.
- Encode categorical features.
- Standardize numerical features.
- Train and compare multiple machine learning models.
- Apply cross-validation to evaluate model performance.
- Implement ensemble learning techniques.
- Analyze model performance using evaluation metrics and confusion matrices.
- Understand overfitting and the importance of pruning.

3. Dataset

**Dataset:** Titanic Survival Dataset

The dataset contains information about Titanic passengers.

**Target Variable:** `survived`

- `0`: Passenger did not survive.
- `1`: Passenger survived.

### Selected Features

| Feature | Description |
|---|---|
| pclass | Passenger's ticket class |
| sex | Passenger's gender |
| age | Passenger's age |
| sibsp | Number of siblings/spouses aboard |
| parch | Number of parents/children aboard |
| fare | Ticket fare |
| embarked | Port of embarkation |

4. Technologies and Libraries

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

 5. Data Preprocessing

The following preprocessing techniques are implemented:

1. **Missing Value Handling:** Median imputation is used for numerical features, while the most frequent value is used for categorical features.
2. **Outlier Handling:** IQR-based clipping is applied to reduce the effect of extreme values.
3. **Categorical Encoding:** One-Hot Encoding converts categorical variables into numerical representations.
4. **Feature Scaling:** StandardScaler standardizes numerical features.
5. **Data Splitting:** The dataset is divided into 80% training data and 20% testing data.

A Pipeline and ColumnTransformer are used to organize preprocessing and model training.

6. Machine Learning Models

Three supervised learning algorithms are implemented:

### Decision Tree Classifier
A tree-based algorithm that makes predictions using decision rules. Maximum depth and minimum sample requirements are used to control overfitting.

### Gaussian Naive Bayes
A probabilistic classification algorithm based on Bayes' theorem. It assumes that features follow a Gaussian distribution within each class.

### Support Vector Machine (SVM)
A classification algorithm that finds an optimal decision boundary between classes. An RBF kernel is used to handle nonlinear relationships.

7. Ensemble Learning

Two ensemble techniques are implemented:

### Bagging (Bootstrap Aggregating)
Bagging trains multiple decision trees on different randomly sampled subsets of the training data and combines their predictions.

It helps reduce variance and improve model stability.

### AdaBoost (Adaptive Boosting)
AdaBoost combines multiple weak learners into a stronger classifier. It gives more attention to incorrectly classified samples during training.

Both ensemble techniques are evaluated to understand their effectiveness on noisy data.

 8. Model Evaluation

The models are evaluated using 5-Fold Stratified Cross-Validation and a separate testing dataset.

The following evaluation metrics are used:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many positive predictions are actually positive.
- **Recall:** Measures how many actual positive cases are correctly identified.
- **F1-Score:** Provides a balance between precision and recall.

Visualizations

The notebook includes:

- Model performance comparison bar chart.
- Confusion matrices.
- Classification reports.
- Overfitting and pruning comparison.

9. Overfitting and Pruning

Overfitting occurs when a model learns the training data too closely, including noise and unnecessary patterns.

Decision Tree pruning and depth restrictions help control model complexity and improve generalization to unseen data.

10. How to Run the Project

Step 1: Clone the Repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```
Step 2: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

 Step 3: Launch Jupyter Notebook

```bash
jupyter notebook
```

11. Conclusion

This project demonstrates how machine learning models can be used to classify noisy real-world data.

By applying data preprocessing, Decision Tree, Gaussian Naive Bayes, Support Vector Machine, and ensemble techniques such as Bagging and AdaBoost, different classification approaches can be compared.

The evaluation results help identify the strengths and weaknesses of individual models and ensemble methods.

The project also demonstrates the importance of handling missing values, outliers, feature scaling, cross-validation, and overfitting when developing reliable machine learning solutions.


**Framework:** Scikit-learn
