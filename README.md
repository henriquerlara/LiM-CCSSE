# Causal CSSE

CCSSE is a method for generating counterfactual explanations by integrating causal discovery algorithms (LiM or DirectLiNGAM).

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running CCSSE with Your Own Dataset

#### Basic Usage

```python
from ccsse import CCSSE

ccsse = CCSSE(
    dataset_path="path/to/your/dataset.csv",
    class_name="target",  # Name of the target column
    bb_model="rf",  # "rf" for RandomForest or "rn" for MLPClassifier
    samples=5,  # Number of samples to generate counterfactuals for
    K=3,  # Number of counterfactuals per sample
    generation=10,  # Number of generations for genetic algorithm
    discovery_method="lingam",  # "lingam" or "lim"
    dis_con=None  # Optional: list indicating variable types (1=continuous, 0=categorical)
)

# Run causal counterfactual generation
ccsse.run_causal()

# Access results
for sample_idx in ccsse.run_dict:
    if sample_idx != 'global_numbers':
        original = ccsse.run_dict[sample_idx]['original_instance']
        counterfactuals = ccsse.run_dict[sample_idx]['causal_explain'][0]
        print(f"Sample {sample_idx}: {len(counterfactuals)} counterfactuals found")
```

#### Parameters

**Required:**
- `dataset_path`: Path to your CSV dataset file
- `class_name`: Name of the target/class column (or column index)
- `bb_model`: Black-box model type (`"rf"` or `"rn"`)

**Optional:**
- `samples`: Number of samples to process (default: `None`, processes all test samples)
- `K`: Number of counterfactuals to find per sample (default: `5`)
- `generation`: Number of generations for genetic algorithm (default: `10`)
- `dataset_size`: Limit number of rows to load (default: `None`, loads all)
- `discovery_method`: Causal discovery method - `"lingam"` or `"lim"` (default: `"lingam"`)
- `dis_con`: List indicating variable types - `1` for continuous, `0` for categorical/binary (default: `None`, auto-detected)
- `lim_lambda1`: Regularization parameter for LiM (default: `0`)
- `lim_w_threshold`: Threshold for edges in LiM (default: `0.1`)
- `lim_only_global`: Use only global phase for LiM - faster but less accurate (default: `False`)

#### Specifying Variable Types (dis_con)

When using LiM, you can explicitly specify which variables are continuous vs categorical:

```python
# Example: 4 features where first 3 are continuous and last is binary
dis_con = [1, 1, 1, 0]  # X0=continuous, X1=continuous, X2=continuous, X3=binary

ccsse = CCSSE(
    dataset_path="dataset.csv",
    class_name="target",
    bb_model="rf",
    discovery_method="lim",
    dis_con=dis_con
)
```

If `dis_con` is not provided, the code will automatically infer variable types:
- Float columns → continuous (1)
- Integer columns with >10 unique values → continuous (1)
- Integer columns with ≤10 unique values → categorical (0)
- Object/string columns → categorical (0)

#### Accessing Causal Relationships

After initialization, you can access the discovered causal relationships:

```python
# Causal effects discovered
print(ccsse.df_causal_effects)

# Causal order
print(ccsse.causal_order)
```

## Benchmark

The `benchmark/` directory contains code to compare LiM and DirectLiNGAM on synthetic datasets.

### Running the Benchmark

```bash
python benchmark/compare_causal_algorithms.py
```

This will:
1. Generate three types of synthetic datasets:
   - **Numeric**: All continuous variables
   - **Categorical**: All binary variables
   - **Mixed**: Combination of continuous and binary variables
2. Run both LiM and DirectLiNGAM on each dataset
3. Compute metrics:
   - Precision, Recall, F1-score
   - Structural Hamming Distance (SHD)
   - Mean Absolute Error (MAE)
   - Mean Squared Error (MSE)

### Benchmark Configuration

Edit `benchmark/compare_causal_algorithms.py` to customize:

```python
SEED = 3                    # Random seed
THRESHOLD = 0.10           # Edge threshold for LiM
LAMBDA1 = 0                # Regularization for LiM
ONLY_GLOBAL = False        # Use only global phase for LiM
GENERATE_GRAPHS = False    # Set to True to generate graph visualizations

N_NUM = 5000               # Number of samples for numeric dataset
N_CAT = 5000               # Number of samples for categorical dataset
N_MIX = 5000               # Number of samples for mixed dataset
```

### Generating Datasets

You can generate and save all three dataset types using:

```python
from benchmark.dataset_generation import save_all_datasets

# Generate and save all three dataset types as CSV files
save_all_datasets(output_dir="datasets", n=5000, seed=3)
```

This will create CSV files:
- `numeric_n5000_seed3.csv`: Numeric dataset
- `categorical_n5000_seed3.csv`: Categorical dataset
- `mixed_n5000_seed3.csv`: Mixed dataset

### Generating Graph Visualizations

Set `GENERATE_GRAPHS = True` in `benchmark/compare_causal_algorithms.py` to generate PNG visualizations of the causal graphs.

Graphs will be saved in the `graphs/` directory with names like:
- `{dataset_name}_true.png`: Ground truth causal graph
- `{dataset_name}_lim.png`: Graph discovered by LiM
- `{dataset_name}_lingam.png`: Graph discovered by DirectLiNGAM

**Note**: Graph generation requires Graphviz to be installed on your system.

