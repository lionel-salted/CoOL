# Causes of Outcome Learning

To install the 'CoOL' package, you can run below code in R

```{r}
if(!require("devtools")) install.packages("devtools")
devtools::install_github("ekstroem/CoOL")
```

In order to plot dendrograms, you will also need to install the 'ggtree' package using below code in R
```{r}
if (!requireNamespace("BiocManager", quietly = TRUE))
    install.packages("BiocManager")
BiocManager::install("ggtree")
```

## Python port

This repository also contains a Python package that ports the R API to NumPy,
Pandas, SciPy, and Matplotlib. The original Rcpp training kernel has been
ported to a `pybind11` C++ extension and the package also includes a pure
Python/NumPy fallback for easier testing and development.

Install from the repository root:

```bash
python -m pip install .
```

Install with test dependencies:

```bash
python -m pip install ".[test]"
pytest
```

Minimal usage:

```python
import cool

data = cool.working_example(10_000, random_state=1)
y = data["Y"]
x = cool.binary_encode_exposure_data(data.drop(columns=["Y"]))

model = cool.initiate_neural_network(inputs=x.shape[1], output=y, hidden=5, random_state=1)
model = cool.train_neural_network(
    X_train=x,
    Y_train=y,
    X_test=x,
    Y_test=y,
    model=model,
    lr=[1e-4, 1e-5, 1e-6],
    epochs=1000,
    patience=100,
    monitor=False,
    input_parameter_reg=1e-3,
    batch_size=32,
    progress_bar=True,
)

predicted_risk = cool.predict_risks(x, model)
risk_contributions = cool.layerwise_relevance_propagation(x, model)
groups = cool.sub_groups(risk_contributions, number_of_subgroups=3)
```

For migration from R, the package also exports aliases such as
`CoOL_0_working_example`, `CoOL_1_initiate_neural_network`,
`CoOL_2_train_neural_network`, and `CoOL_5_layerwise_relevance_propagation`.
