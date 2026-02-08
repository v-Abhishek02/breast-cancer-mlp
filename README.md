# 🧠 Breast Cancer Detection using Multi-Layer Perceptron (MLP)

## 📌 Project Overview

This project implements a **manually coded Multi-Layer Perceptron (MLP)** neural network to classify breast cancer cases as **Benign** or **Malignant** using the **Breast Cancer Wisconsin Dataset**.  
The model is trained and validated using **K-Fold Cross Validation**, and the results are deployed through an **interactive Streamlit dashboard**.

---

## 🎯 Objectives

- Implement MLP from scratch (without deep learning libraries)
- Perform data preprocessing and normalization
- Apply K-Fold Cross Validation for robust evaluation
- Analyze model performance using multiple metrics
- Deploy results via an interactive web dashboard

---

## 🛠️ Technologies Used

- Python  
- NumPy, Pandas  
- Scikit-learn  
- Matplotlib, Seaborn  
- Plotly  
- Streamlit  
- GitHub  

---

## 📂 Dataset

- **Breast Cancer Wisconsin Dataset**
- Features represent tumor characteristics such as:
  - Radius
  - Texture
  - Perimeter
  - Area
  - Smoothness
  - And other statistical measurements

### 🎯 Target Variable
- **0 → Benign**
- **1 → Malignant**

---

## 🧠 Model Architecture

- **Input Layer:** Feature vector (30 features)
- **Hidden Layer 1:** 12 neurons
- **Hidden Layer 2:** 12 neurons
- **Output Layer:** 2 neurons (Binary classification)
- **Activation Function:** Sigmoid
- **Optimization:** Gradient Descent (Backpropagation)

---

## 🔁 Cross Validation

- **Technique:** K-Fold Cross Validation  
- **Number of folds:** 5  
- **Purpose:** Reduce overfitting and ensure better generalization  

---

## 📊 Evaluation Metrics

- Accuracy  
- Precision  
- Recall  
- F1-Score  
- Confusion Matrix  
- ROC Curve & AUC Score  
- Train vs Test Accuracy Comparison  

---

## 🖥️ Streamlit Dashboard Features

- Interactive patient input sliders
- Real-time breast cancer prediction
- Cross-validation accuracy visualization
- Train vs Test accuracy comparison
- ROC curve with AUC score
- Downloadable classification report (CSV)

---

## 🏗️ Project Architecture

Google Colab
↓
Data Preprocessing & Manual MLP Training
↓
Model & Metrics Saved (.pkl, .npy)
↓
VS Code Project
↓
Streamlit Dashboard
↓
GitHub Repository
↓
Streamlit Cloud Deployment


## 📁 Final Project Structure
breast-cancer-mlp/
│
├── app.py
├── README.md
├── requirements.txt
│
├── model/
│   ├── mlp_manual_model.pkl
│   ├── scaler.pkl
│
├── data/
│   └── breast_cancer_cleaned.csv

---

## 🚀 Live Demo

🔗 **Live App URL:**(https://breast-cancer-mlp-prediction.streamlit.app/)

---

## 👨‍🎓 Author

**Abhishek Vishwakarma**  
BSc IT | MSc (DS / AI)  
Project-Machine Learning/ANN 
