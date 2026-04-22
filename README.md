# comparison-of-different-ml-models-on-dataset-
first small  working ML project to predict online shop revenue based on the data set . The program uses 5 classification models (KNN , Naive Bayes , SVM , Logistic Regression , Neural Network )  
# Online Shoppers Purchase Intention Prediction

## Project Overview
This is my first end-to-end machine learning project that predicts whether an online shopping session will result in a purchase (revenue) based on user behavior metrics.

## Dataset
- **Source**: Download the dataset from UCI Machine Learning Repository:

[Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/ml/datasets/Online+Shoppers+Purchasing+Intention+Dataset)

*Instructions:*
1. Download the online_shoppers_intention.csv file
2. Place it in the same folder as the Python script
3. Run the script
- **Features**: 18 features including page visit durations, bounce rates, exit rates, page values, traffic type, visitor type, etc.
- **Target**: `Revenue` (binary classification - True/False)

## Models Implemented
1. **Logistic Regression** - 85.2% accuracy
2. **Neural Network (TensorFlow/Keras)** - 85.6% accuracy  
3. **SVM** - 84.7% accuracy
4. **K-Nearest Neighbors** - 70.4% accuracy
5. **Naive Bayes** - 0.25% accuracy

## Key Techniques
- Train/Validation/Test split (70/10/20)
- StandardScaler for feature normalization
- Random Oversampling to handle class imbalance
- Multiple model comparison with accuracy, precision, and F1 scores
- ROC curves for best-performing models

## Results
=========================final best model=========================
Logistic Regression  0.851987   0.517606  0.616999
                SVM  0.847121   0.507843  0.578771
     Neural Network  0.856042   0.535885  0.557908


## Requirements
- pandas, matplotlib, scikit-learn, imbalanced-learn, tensorflow
