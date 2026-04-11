# LLM Pipeline: Analysis, Embedding, and Basin Description Generation

This directory contains code for the LLM-related components of our research, including embedding analysis, embedding generation, and basin description generation. Most workflows are implemented as Python notebooks located in the `notebook` directory:

- `a_embedding_analysis_hydrollm.ipynb`: <br>
Conducts embedding analysis for all candidate embedder LLMs using the HydroLLM-Benchmark dataset.

- `b_embedding_analysis_basin_data.ipynb`: <br>
Runs embeddings for all candidate embedder LLMs. The input can be either basin attributes in JSON format or textual basin descriptions.

- `c_generate_basin_description.ipynb`: <br>
Generates basin descriptions using all candidate decoder LLMs.


Additional Python scripts are provided as utilities. Their usage is described below.

## Convert Basin Attribute CSV to JSON (basin_attribute_csv_to_json.py)

This script converts basin attribute CSV files into JSON format. Since the implementation depends on the CSV structure, the code may need to be updated when new formats are introduced. Currently, Version 1 and Version 2 are supported.


## PCA Utility (pca.py)

This script performs PCA compression on basin embeddings and allows users to extract embeddings with a specified number of dimensions.

The input embedding file must be a pickle containing a two-column DataFrame:

LOC_ID | embedding

	•	LOC_ID: basin identifier
	•	embedding: NumPy array (original embedding vector)


### Use and slice fitted PCA matrix

You can extract embeddings with a desired dimension using `use_pca_component`.

Example
```
from pca import use_pca_component

df_32d = use_pca_component(
    fitted_pca_pickle="fitted_pca_desc_gpt-4o-mini_2048_openai.pkl",
    target_dim=32
)
```
Output Format

The function returns a DataFrame:

LOC_ID | embedding

	•	LOC_ID: basin identifier
	•	embedding: NumPy array of length target_dim

### Convert to NumPy Matrix (for model training)

If you need a matrix for training (e.g., LSTM):

```
import numpy as np

embeddings = np.vstack(df_32d["embedding"].values)
ids = df_32d["LOC_ID"].values
```

	•	embeddings → shape (n_basins, target_dim)
	•	ids → basin IDs aligned with X
