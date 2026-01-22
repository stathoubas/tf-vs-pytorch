# TensorFlow vs PyTorch Neural Network Comparison

A comparison of the outputs of two neural network models with exactly the same architecture and hyper-parameters trained on the same open-source public transportation usage dataset ([Kaggle dataset](https://www.kaggle.com/datasets/ifuurh/public-transportation-passenger-counts?resource=download)). 

One model is implemented in TensorFlow (`train_tensorflow.ipynb`) and the other in PyTorch (`train_torch.ipynb` which also uses the `CategoricalRegressionModel` class defined in `model_torch.py`). The comparison is done in `model_comparison.ipynb`.

## Repository Structure

```
.
├── notebooks/
│   ├── train_tensorflow.ipynb    # TensorFlow model training
│   ├── train_torch.ipynb          # PyTorch model training
│   └── model_comparison.ipynb     # Model comparison analysis
├── src/
│   └── model_torch.py             # PyTorch model architecture
├── requirements.txt               # Python dependencies
└── README.md
```

## Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd pytorch_mi
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset**
   - Download the dataset from [Kaggle](https://www.kaggle.com/datasets/ifuurh/public-transportation-passenger-counts?resource=download)
   - Place `public_transport.parquet` in the `notebooks/` directory

## Usage

**Important:** Run the notebooks in this order:

1. **`train_tensorflow.ipynb`** - Trains the TensorFlow model and generates `df_train.csv`
2. **`train_torch.ipynb`** - Trains the PyTorch model (requires `df_train.csv`)
3. **`model_comparison.ipynb`** - Compares both models (requires trained model files)

## Requirements

- Python 3.10+
- PyTorch 2.9.1 (CPU version)
- TensorFlow 2.20.0

## Note

This is exploratory code for research and comparison purposes.