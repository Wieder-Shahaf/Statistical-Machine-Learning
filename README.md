# Statistical Machine Learning

How much does a forest gain over a single decision tree? This collection pairs Python implementations of k-NN, perceptron, and SVM classifiers with notebooks on optimization and model selection.

## One experiment on wine quality

The notebook turns a quality score above 5 into the positive class, holds out 40% of the records, and compares three models on the same split. All three use a maximum tree depth of 12.

| Model | Training accuracy | Held-out accuracy |
|---|---:|---:|
| Decision tree | 98.96% | 72.81% |
| Random forest, 100 trees | 99.90% | 80.16% |
| Random forest, 100 trees, all features available at each split | 99.90% | 78.75% |

The two forests fit the training set equally well. Allowing feature sampling gave the better held-out result on this split. The notebook also plots test accuracy as the number of trees increases. [Open the experiment](DecisionTrees%26RandomForest.ipynb) · [Input CSV](winequality-red.csv)

## Explore the other work

- **Classification from first principles.** Inspect how neighbors vote and how the linear models update their weights. [k-NN](k_Nearest_Neighbors.py) · [Perceptron and SVM](SVM%26Perceptron.py)
- **Optimization.** Compare gradient descent and stochastic gradient descent across learning rates. [Optimization notebook](GD%26SGD.ipynb)
- **Model selection.** Compare SVM kernels and hyperparameters on Fashion-MNIST using cross-validation. [Computer vision notebook](SVM_CrossValidation_ComputerVision/SVM_CrossValidation_ComputerVision.ipynb)

The notebooks contain saved outputs. To rerun the wine experiment, start Jupyter in the repository root with pandas, scikit-learn, and Matplotlib installed so the notebook can read its adjacent CSV.
