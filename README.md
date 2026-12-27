# FlowImpute

This project focuses on the missing value imputation problem in traffic flow data, providing a complete solution from basic methods to deep learning. The project supports various imputation algorithms and includes comprehensive training, evaluation, and visualization workflows.

## Project Structure

```text
FlowImpute/
├── common/                    # Common utility modules
│   ├── metrics.py            # Evaluation metrics (MAE, RMSE, MAPE, etc.)
│   └── utils.py              # Utility functions (data loading, normalization, etc.)
├── config/                    # Configuration files
│   └── set.conf              # Model and data configuration
├── data/                      # Data directory
│   ├── hz_4x4/               # Hangzhou 4x4 road network data
│   └── manhattan_28x7/       # Manhattan 28x7 road network data
├── imputation_models.py      # Imputation model implementations 
├── module.py                  # Core model architecture
├── prepareData.py             # Data preprocessing and preparation
├── train.py                   # Main model training script
├── test_imputation.py         # Imputation method testing script
└── utils.py                   # Auxiliary utility functions
```

### Installation

```bash
pip install -r requirements.txt
```

### Data Preparation

1. Place the road network relation file at `data/{dataset_name}/roadnet_relation.pkl`
2. Place the traffic state data file at `data/{dataset_name}/rawstate.pkl`
3. Run the data preprocessing script to generate training data:

```bash
python prepareData.py --config config/set.conf
```

### Testing Imputation Methods

```bash
python test_imputation.py
```


## Acknowledgments

Thanks to all researchers and developers who have contributed to this project.

