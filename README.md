# Perceptron and Clustering Implementations

This repository contains a collection of Python scripts that implement and demonstrate the functionality of single-layer perceptrons, multi-layer perceptrons, and the K-Means clustering algorithm. The project is divided into two main parts.

## Part 1: Perceptron Fundamentals

This section includes scripts that cover the basic principles of perceptrons, from simple linear classification to solving non-linear problems with a multi-layer architecture.

### Project Structure

- **`single_perceptron.py`**: A script for testing a single perceptron. It accepts user input for weights and bias, performs linear classification on a given dataset, and visualizes the data points and the resulting decision boundary.

- **`perceptron_learning_algorithm.py`**: An implementation of the Perceptron Learning Algorithm. This script trains a single perceptron from scratch to learn the weights and bias required to solve the logical AND problem.

- **`mlp_xor.py`**: A script that tests a pre-defined Multi-Layer Perceptron (MLP) on the non-linear XOR problem, demonstrating how multiple layers can overcome the limitations of a single perceptron.

## Part 2: KDD Dataset Analysis

This section applies machine learning models to a real-world dataset to perform classification and clustering.

### Project Structure

- **`kdd_analysis.py`**: This script uses a sample of the KDD dataset (`Sample_KDD.csv`) to perform several tasks:
  1.  **Dataset Splitting**: The data is randomly split into a 70% training set and a 30% testing set.
  2.  **Perceptron Classification**: A single perceptron classifier is trained on the training data to distinguish between 'normal' and 'anomaly' records, and its performance is evaluated on the testing data.
  3.  **K-Means Clustering**: The K-Means algorithm is applied to the entire dataset for a range of `k` values (2, 3, 4, 5). The script then reports the percentage of normal and anomaly records within each resulting cluster.

## Requirements

The scripts require the following Python libraries:

- `pandas`
- `scikit-learn`
- `numpy`
- `matplotlib`

You can install them all by running:

```bash
pip install pandas scikit-learn numpy matplotlib
```

## How to Run the Scripts

Navigate to the project directory in your terminal and run any of the scripts using the `python` command.

```bash
# To run the single perceptron tester
python "single perceptron.py"

# To run the perceptron learning algorithm
python perceptron_learning_algorithm.py

# To run the MLP XOR test
python mlp_xor.py

# To run the KDD dataset analysis
python kdd_analysis.py
```
