 Real-Time Credit Card Fraud Detection System

A machine learning–based system that detects fraudulent credit card transactions in real time. The project handles extreme class imbalance using SMOTE and provides an interactive Streamlit dashboard for live fraud prediction and analysis.

Problem Statement

Credit card fraud results in significant financial losses and requires fast, accurate detection. Since fraudulent transactions are rare, traditional machine learning models often fail due to class imbalance.
This project addresses the challenge by building a real-time fraud detection system with proper preprocessing, imbalance handling, and evaluation.

 Key Features

Real-time fraud prediction with probability scores

Handles highly imbalanced data using SMOTE

Interactive Streamlit dashboard

Supports both test-set simulation and new transaction input

Visual performance evaluation (ROC-AUC, confusion matrix)

 Tech Stack

Language: Python

Frontend: Streamlit

Machine Learning: Scikit-learn

Imbalance Handling: Imbalanced-learn (SMOTE)

Data Processing: Pandas, NumPy

Visualization: Matplotlib, Seaborn

Dataset: Kaggle Credit Card Fraud Detection Dataset

 Project Structure
credit-card-fraud-detection/
│
├── code.py                # Streamlit application
├── creditcard.csv        # Dataset (from Kaggle)
├── requirements.txt      # Project dependencies
└── README.md             # Project documentation

 Dataset Description

Total Transactions: 284,807

Fraudulent Transactions: 492

Features:

Time – Seconds elapsed between transactions

Amount – Transaction amount

V1–V28 – PCA-transformed features

Class – Target variable (0 = Legit, 1 = Fraud)

 Methodology
1️⃣ Data Preprocessing

Removed target column (Class)

Standardized features using StandardScaler

Stratified train-test split to preserve class distribution

2️⃣ Handling Class Imbalance

Fraud cases represent less than 1% of the data

Applied SMOTE to oversample the minority (fraud) class

Prevented model bias toward legitimate transactions

3️⃣ Model Training

Trained a Logistic Regression classifier

Chosen for interpretability and real-time performance

Outputs both class prediction and fraud probability

 Model Evaluation

The model is evaluated using:

ROC-AUC Score

Confusion Matrix

Precision, Recall, and F1-score

Special emphasis is placed on recall for fraud detection to minimize missed fraudulent transactions.

 Real-Time Fraud Detection

The Streamlit app supports:

Test Transaction Simulation:
Select unseen test transactions using a slider

Manual Transaction Input:
Enter new transaction values to simulate real-world usage

Each transaction is classified instantly with a fraud probability score.
