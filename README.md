# Early Network Classifier
### Machine Learning Framework for Early Network Traffic Classification with Delayed Budgeted Labels


## Project Overview
<!-- 
This project implements an early network traffic classification framework using machine learning. It classifies network traffic before the complete flow is observed and requests delayed labels only for low-confidence predictions, reducing labeling cost. The implementation uses the CESNET dataset and is based on the research paper **"Early Traffic Classification with Delayed Budgeted Labels."** -->

Early network traffic classification enables network flows to be identified before the complete flow is observed, allowing faster security analysis and traffic management. This project implements a machine learning framework using Decision Tree, Extra Trees, and Random Forest models on the CESNET TLS Year22 dataset.

To reduce labeling cost, the framework requests delayed labels only for low-confidence predictions and evaluates deployment performance using Chronological Replay.

## System Architecture

The following diagram illustrates the overall workflow of the proposed early network traffic classification framework.

![System Architecture](plots/Architecture_Diagram.jpeg)

---

## Workflow

1. Data preprocessing and feature engineering
2. Train Decision Tree, Extra Trees, and Random Forest models
3. Select the best-performing model
4. Predict traffic class and confidence score
5. Accept high-confidence predictions (≥ 0.70)
6. Request delayed labels for low-confidence predictions
7. Evaluate predictions using Chronological Replay

---

## Results

| Model | Accuracy |
|-------|---------:|
| Decision Tree | 71.91% |
| Extra Trees | 77.05% |
| **Random Forest** | **80.16%** |

The delayed-label framework demonstrates approximately **86% overall accuracy** during Chronological Replay using oracle (true) labels for evaluation.

> **Note:** Delayed labels are used only for evaluation. The Random Forest model is **not retrained** online.

---

## Repository Structure

<!-- 1. Data_Preprocessing.ipynb
2. Model_Training.ipynb
3. Model_Comparison.ipynb
4. Results_Analysis.ipynb
5. Online_Early_Classification.ipynb
6. Chronological_Replay.ipynb
7. Early_Classification_Agent.ipynb -->

```text
Early-Network-Classifier/
│
├── data/                  # CESNET TLS Year22 dataset (not included)
├── models/                # Trained machine learning models
├── notebooks/             # Data preprocessing, model training, evaluation, and Chronological Replay
├── plots/                 # Architecture diagram and result visualizations
├── results/               # Model performance and evaluation outputs
├── src/                   # Reusable Python source code
├── .gitignore             # Git ignore configuration
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```
---

## Requirements

- Python 3.11
- pandas
- numpy
- scikit-learn
- matplotlib
- joblib
- jupyter

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
jupyter notebook
```

Download the CESNET dataset and place it inside the `data/` directory.

---

## Model Settings

- Algorithm: Random Forest
- Number of Trees: 85
- Maximum Depth: 20
- Confidence Threshold: 0.70

---

## Limitations

- Random Forest does not support incremental (`partial_fit`) learning.
- Delayed labels are used only for evaluation and not for online retraining.
- The framework has been evaluated offline using Chronological Replay rather than on a live network.

---

## Future Work

- Implement an online learning model that supports incremental updates.
- Explore adaptive confidence thresholds.
- Evaluate the framework in a real-time deployment environment.



<!-- ## Author

Priyanshu Kumari  
B.Tech, Computer Science and Engineering  
National Institute of Technology Mizoram -->


<!-- # Supervisor

**Lalhruaizela Chhangte**

Department of Computer Science and Engineering
National Institute of Technology Mizoram -->