🌸 Iris Flower Classification using K-Nearest Neighbors (KNN)
Project 2 — DecodeLabs Industrial Training Kit | Batch 2026

Overview
This project implements a complete Supervised Machine Learning pipeline using the classic Iris dataset and the K-Nearest Neighbors (KNN) algorithm. The objective is to classify Iris flowers into three species — Setosa, Versicolor, and Virginica — based on four physical measurements: sepal length, sepal width, petal length, and petal width.
The project follows the IPO Framework (Input → Process → Output), covering every stage of a real-world ML workflow from raw data loading to model evaluation and visualization.

What This Project Covers

Data Exploration — Loading and analyzing the Iris benchmark dataset (150 samples, 4 features, 3 balanced classes)
Feature Scaling — Applying StandardScaler to normalize features and eliminate distance bias in the KNN algorithm
Train-Test Split — Dividing data 80/20 with shuffling and stratification to ensure unbiased evaluation
Elbow Method — Iterating over K values to identify the optimal number of neighbors
Model Training — Training KNeighborsClassifier using scikit-learn's fit-predict pipeline
Evaluation — Measuring performance using Accuracy, F1 Score, and Confusion Matrix
Visualization — Generating a 4-panel output including the Elbow Curve, Confusion Matrix, Feature Distribution, and 2D Decision Boundary
