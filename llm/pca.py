import pickle
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def read_embeddings(embed_pickle: str) -> pd.DataFrame:
    with open(embed_pickle, "rb") as f:
        df = pickle.load(f)
    return df


def save_fitted_pca(
    df_embeddings: pd.DataFrame,
    max_dim: int,
    filename_out: str
) -> None:

    # Extract IDs
    basin_ids = df_embeddings["LOC_ID"].values

    # Stack embeddings into matrix
    embedding_matrix = np.vstack(df_embeddings["embedding"].values)

    # Fit PCA
    pca = PCA(n_components=max_dim)
    pca_matrix = pca.fit_transform(embedding_matrix)

    # Store as two-column format again
    df_pca = pd.DataFrame({
        "LOC_ID": basin_ids,
        "embedding": list(pca_matrix)
    })

    with open(filename_out, "wb") as f:
        pickle.dump(
            {
                "pca_df": df_pca,
                "pca_model": pca
            },
            f
        )


def use_pca_component(
    fitted_pca_pickle: str,
    target_dim: int
) -> pd.DataFrame:

    with open(fitted_pca_pickle, "rb") as f:
        data = pickle.load(f)

    df_pca = data["pca_df"]

    # Extract matrix
    pca_matrix = np.vstack(df_pca["embedding"].values)

    if target_dim > pca_matrix.shape[1]:
        raise ValueError("target_dim exceeds fitted dimension")

    # Slice dimensions
    pca_matrix_sliced = pca_matrix[:, :target_dim]

    # Return same two-column structure
    return pd.DataFrame({
        "LOC_ID": df_pca["LOC_ID"].values,
        "embedding": list(pca_matrix_sliced)
    })


if __name__ == "__main__":
    embeddings_target = read_embeddings(
        embed_pickle="embeddings_desc_gpt-4o-mini_2048_openai.pkl"
    )
    print(embeddings_target["embedding"].iloc[0].shape)
    print(embeddings_target.head())

    save_fitted_pca(
        df_embeddings=embeddings_target,
        max_dim=256,
        filename_out="fitted_pca_desc_gpt-4o-mini_2048_openai.pkl"
    )
    sliced_matrix = use_pca_component(
        fitted_pca_pickle="fitted_pca_desc_gpt-4o-mini_2048_openai.pkl",
        target_dim=32
    )
    print(sliced_matrix["embedding"].iloc[0].shape)
    print(sliced_matrix.head())
