# Titanic Predictive Modeling Using Machine Learning

## Introduction

This project uses Machine Learning to predict whether a passenger on the Titanic survived based on passenger information. The project demonstrates the complete supervised learning workflow, including data preprocessing, model training, evaluation, and performance comparison.

## Tools and Libraries

* Python
* Pandas
* Scikit-learn
* Matplotlib

## Dataset

The Titanic dataset contains information about passengers such as:

* Passenger Class (Pclass)
* Gender (Sex)
* Age
* Fare
* Survival Status

## Data Preprocessing

The following preprocessing steps were performed:

1. Filled missing values in the Age column using the mean.
2. Filled missing values in the Embarked column using the mode.
3. Converted the Gender column into numerical values for machine learning.

## Machine Learning Algorithms

### Decision Tree Classifier

A Decision Tree model was trained using the processed dataset.

**Accuracy:** 74.86%

### Random Forest Classifier

A Random Forest model was trained and compared with the Decision Tree model.

**Accuracy:** 78.77%

## Model Evaluation

The model performance was evaluated using:

* Accuracy Score
* Confusion Matrix

The confusion matrix provides a detailed comparison between the actual passenger survival outcomes and the model's predictions.

## Results

| Model         | Accuracy |
| ------------- | -------- |
| Decision Tree | 74.86%   |
| Random Forest | 78.77%   |

The Random Forest model achieved better performance than the Decision Tree model.

## Conclusion

This project demonstrates the fundamentals of supervised machine learning. It covers data preprocessing, model training, prediction, evaluation, and comparison of multiple algorithms. The Random Forest model provided the highest prediction accuracy for this dataset.
