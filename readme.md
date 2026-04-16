Digital Fraud Detection System

A robust machine learning-based system designed to detect fraudulent digital payment transactions with high accuracy. This project uses a multi-model approach and handles imbalanced datasets effectively to identify fraud in real-time scenarios.

📖 Overview

With the increasing use of digital payments, fraud detection has become a critical challenge. This project builds an end-to-end pipeline that:

Preprocesses transaction data
Trains multiple ML models
Evaluates performance using standard metrics
Identifies fraudulent transactions efficiently
⚙️ Features
🔍 Detects fraudulent transactions (Binary Classification)
⚖️ Handles class imbalance using SMOTE
📊 Compares multiple models for best performance
📈 Visualizes ROC curves and confusion matrices
⚡ Designed for real-time prediction systems
🧩 Modular and scalable architecture
🧠 Models Used
Logistic Regression
Random Forest
XGBoost (Best Performing Model)
📊 Evaluation Metrics
Precision
Recall
F1 Score
ROC-AUC Score
Confusion Matrix
ROC Curve
🏗️ Project Structure
project/
│
├── data_preprocessing.py
├── baseline_models.py
├── xgboost_model.py
├── evaluate.py
├── main.py
🔧 Tech Stack
Python
pandas, numpy
scikit-learn
imbalanced-learn (SMOTE)
xgboost
matplotlib
📌 Results
Model	ROC-AUC
Logistic Regression	~0.9698
Random Forest	~0.9731
XGBoost	~0.9788
📂 Dataset
Kaggle Fraud Detection Transactions Dataset
▶️ How to Run
# Clone the repository
git clone https://github.com/your-username/fraud-detection-system.git

# Navigate to project folder
cd fraud-detection-system

# Install dependencies
pip install -r requirements.txt

# Run the project
python main.py
🔮 Future Improvements
Deploy using Flask / FastAPI
Add real-time streaming (Kafka)
Implement Graph Neural Networks (GNN)
Build a dashboard using Streamlit
🏁 Conclusion

This project demonstrates how machine learning can be effectively used to detect fraudulent financial transactions with high accuracy and scalability, making it suitable for real-world applications.