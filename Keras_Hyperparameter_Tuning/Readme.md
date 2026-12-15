# Automated Hyperparameter Optimization with KerasTuner

An end-to-end Deep Learning experimentation framework implementing **Random Search, Bayesian Optimization, and Hyperband** to automate hyperparameter selection and optimize Convolutional Neural Network (CNN) architectures using TensorFlow, Keras, and KerasTuner.

The project explores systematic search-space configuration, adaptive resource allocation, validation-driven model selection, and comparative performance evaluation across multiple hyperparameter optimization strategies.

---

## Overview

Hyperparameter optimization plays a critical role in developing high-performing Deep Learning models. Parameters such as learning rate, network depth, convolutional filters, dropout rate, and dense-layer dimensions directly influence model convergence, generalization, and computational efficiency.

This project implements three different optimization algorithms through KerasTuner to investigate how automated search strategies identify effective model configurations.

Instead of relying entirely on manual experimentation, the framework provides a structured optimization pipeline for exploring candidate architectures and evaluating their performance.

## Key Features

- Automated hyperparameter search using KerasTuner.
- CNN architecture optimization with dynamically configurable layers.
- Random Search for stochastic hyperparameter exploration.
- Bayesian Optimization for guided search-space exploration.
- Hyperband for adaptive resource allocation.
- Configurable convolutional blocks and filter dimensions.
- Tunable learning rates, optimizers, dropout rates, and dense-layer units.
- Early stopping and adaptive learning-rate scheduling.
- Validation-driven model selection.
- Automated model checkpoint retrieval and persistence.
- Training and validation performance visualization.
- Confusion matrix and classification report generation.
- Comparative evaluation of optimization strategies.
- JSON-based experiment result storage.

## Optimization Algorithms

### 1. Random Search

Random Search explores randomly sampled combinations of hyperparameters from a predefined search space.

It provides a straightforward approach to identifying promising configurations without exhaustively evaluating every possible combination.

**Implementation:**
`keras_tuner.RandomSearch`

### 2. Bayesian Optimization

Bayesian Optimization uses information from previously evaluated configurations to guide subsequent hyperparameter selection.

It models the relationship between hyperparameter configurations and objective performance to make more informed search decisions.

**Implementation:**
`keras_tuner.BayesianOptimization`

### 3. Hyperband

Hyperband applies adaptive resource allocation to evaluate configurations at different training budgets.

Promising candidates receive additional computational resources, while less promising candidates are eliminated early.

**Implementation:**
`keras_tuner.Hyperband`

## Technical Architecture

The project follows a modular experimentation pipeline:

```text
              Fashion-MNIST Dataset
                       |
                       v
               Data Preprocessing
                       |
                       v
              CNN Model Definition
                       |
                       v
             Hyperparameter Search
                       |
          +------------+------------+
          |            |            |
          v            v            v
      Random       Bayesian     Hyperband
      Search      Optimization
          |            |            |
          +------------+------------+
                       |
                       v
             Best Configuration
                       |
                       v
              Model Training
                       |
                       v
               Model Evaluation
                       |
          +------------+------------+
          |            |            |
          v            v            v
       Accuracy      Loss       Confusion
       Analysis    Analysis      Matrix
          |            |            |
          +------------+------------+
                       |
                       v
             Comparative Analysis
                       |
                       v
             Model & Results Saving
```

## Dataset

**Fashion-MNIST**

The project uses the Fashion-MNIST dataset, a grayscale image classification dataset containing 10 clothing categories.

| Dataset property | Value |
|---|---|
| Training images | 60,000 |
| Testing images | 10,000 |
| Image dimensions | 28 × 28 |
| Channels | 1 |
| Number of classes | 10 |
| Data type | Grayscale images |
| Task | Multi-class classification |

The original training dataset is divided into:

- Training: 50,000 images
- Validation: 10,000 images
- Testing: 10,000 images

### Class Categories

1. T-shirt/top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle boot

## CNN Architecture

The model-building function dynamically constructs CNN architectures based on sampled hyperparameters.

### Architecture Components

- Input Layer
- Convolutional Layers
- Batch Normalization
- Max Pooling
- Flatten Layer
- Fully Connected Dense Layer
- Dropout Regularization
- Softmax Classification Layer

### Tunable Hyperparameters

| Hyperparameter | Search configuration |
|---|---|
| Convolutional blocks | 1–3 |
| Filters | 32–128 |
| Kernel size | 3 × 3, 5 × 5 |
| Dense units | 64–512 |
| Dropout rate | 0.2–0.6 |
| Learning rate | 0.0001–0.01 |
| Optimizer | Adam, RMSprop |

The search space is dynamically defined through KerasTuner's `HyperParameters` interface.

## Model Optimization Objective

The tuning process uses validation accuracy as its primary optimization objective.

```python
objective = "val_accuracy"
```

The model is trained using:

- Loss Function: Sparse Categorical Crossentropy
- Evaluation Metric: Accuracy
- Optimizers: Adam and RMSprop
- Batch Size: 128
- Maximum Training Epochs: 20

The best-performing configurations are retrieved using:

```python
best_hp = tuner.get_best_hyperparameters(
    num_trials=1
)[0]
```

## Training Optimization Techniques

### Early Stopping

Monitors validation loss and stops training when improvement stagnates.

### ReduceLROnPlateau

Dynamically reduces the learning rate when validation loss stops improving.

### Batch Normalization

Normalizes intermediate activations to support stable training.

### Dropout Regularization

Reduces overfitting by randomly deactivating neurons during training.

## Project Structure

```text
KerasTuner-Optimization/
│
├── main.py
├── requirements.txt
│
├── results/
│   ├── random_search/
│   ├── bayesian_optimization/
│   ├── hyperband/
│   ├── best_hyperparameters.json
│   ├── evaluation_results.json
│   ├── strategy_comparison.png
│   └── confusion_matrix/
│
├── saved_models/
│   ├── random_search.keras
│   ├── bayesian_optimization.keras
│   └── hyperband.keras
│
├── logs/
│
├── dataset_visualization.png
└── README.md
```

*Note: The results, model files, and visualizations are generated after execution. Some output directories may be created automatically by KerasTuner.*

## Installation and Setup

### 1. Clone Repository

```bash
git clone https://github.com/Pranav123221/KerasTuner-Optimization.git

cd KerasTuner-Optimization
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

Activate on Linux/macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Execute Project

```bash
python main.py
```

The Fashion-MNIST dataset is downloaded automatically through TensorFlow when first loaded.

## Dependencies

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep Learning framework |
| Keras | Neural network implementation |
| KerasTuner | Automated hyperparameter optimization |
| NumPy | Numerical computation |
| Matplotlib | Data and performance visualization |
| Scikit-learn | Classification metrics and evaluation |

## Experimental Outputs

After execution, the framework generates:

**1. Hyperparameter Optimization Results**
- Best configuration for Random Search.
- Best configuration for Bayesian Optimization.
- Best configuration for Hyperband.

**2. Training Performance**
- Training accuracy curves.
- Validation accuracy curves.
- Training loss curves.
- Validation loss curves.

**3. Evaluation Metrics**
- Test accuracy.
- Test loss.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.

**4. Comparative Analysis**
- Test accuracy comparison across optimization strategies.
- Saved experiment configurations.
- Serialized trained models.

## Performance Evaluation

The optimization methods are evaluated using a common held-out test dataset.

| Metric | Description |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Correct positive predictions |
| Recall | Coverage of actual positive instances |
| F1-score | Harmonic mean of precision and recall |
| Loss | Classification prediction error |

No performance figures are hardcoded. Actual results should be generated by running the experiments.

## Future Improvements

- Expand search-space exploration with additional architectural parameters.
- Integrate Optuna for comparative hyperparameter optimization.
- Implement learning-rate range testing.
- Explore automated neural architecture search.
- Introduce cross-validation-based model evaluation.
- Track experiments using MLflow.
- Add GPU acceleration and computational resource monitoring.
- Implement model explainability techniques.
- Build an interactive experiment dashboard using Streamlit.
- Evaluate optimization efficiency using trial count and computational time.

## Learning Outcomes

Through this implementation, I explored:

- Automated hyperparameter optimization.
- Search-space engineering.
- Bayesian optimization principles.
- Adaptive resource allocation through Hyperband.
- Dynamic CNN architecture configuration.
- Validation-driven model selection.
- Deep Learning regularization techniques.
- Comparative model evaluation.
- Reproducible experimentation workflows.

## Author

**Pranav Sharma**

B.Tech Computer Science Engineering | AI & ML

**Technical Interests:** Machine Learning, Deep Learning, Neural Network Optimization, Generative AI, and AI Engineering.

- GitHub: https://github.com/Pranav123221
- LinkedIn: https://www.linkedin.com/in/pranav-sharma-333b67338/

---

## License

This project is intended for educational, research, and experimentation purposes.

---

**Built with TensorFlow, Keras & KerasTuner.**

*Exploring optimization strategies for more efficient and performance-driven Deep Learning systems.*
