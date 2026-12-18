# MATH-412-Linear-Algebra-for-Data-Scientists
Throughout the semester as a part of a class I designed a mini transformer. A mini transformer is a smaller Transformer used to learn and test attention math, matrix shapes, and training behavior without heavy compute. In AI, it speeds up prototyping, ablations, and teaching before scaling up to full models.

A **mini transformer** is a compact, educational version of the Transformer architecture. Typically stripped down to one or a few layers, small embedding dimensions, and minimal or synthetic data. In AI, teams use them to prototype attention mechanics, debug matrix shapes and numerical stability, run ablations cheaply, and teach how modern LLMs work without GPU cluster overhead.

### Overview & Architecture
This repository's `mini_transformer.py` is a NumPy based cumulative module, designed to be imported and verified from a companion notebook. Rather than training a full language model end to end, it isolates the mathematical building blocks behind sequence modeling and representation analysis:

* **Self-Attention & Residual Blocks:** Computes causal masks (`causal_mask`), scaled dot product scores (`scaled_dot_product_scores`), max shifted `softmax`, masked or unmasked attention (`attention`, `attention_head`), orthogonal projection initializers (`orthogonal_matrix`, `orthogonal_projection_matrices`), ReLU feed forward networks (`feed_forward`), and residual connections (`transformer_block`).
* **Geometry, Rank & Norm Controls:** Provides orthonormal subspace projections (`project_features`), truncated SVD low rank approximations (`low_rank_weight`), and spectral norm scaling (`spectral_normalize`) to reason about capacity and amplification.
* **Dimensionality Reduction & Sparse Heads:** Includes `PCA` and `PCAWithReconstruct.reconstruct` for compressing and reconstructing token representations, alongside `soft_threshold` and coordinate descent LASSO (`lasso_cd`) for sparse linear output heads.
* **Token Feature Clustering (HW11):** Wraps clustering outputs in the `ClusterResult` dataclass (with `n_clusters` and `cluster_sizes` preserving empty clusters), multi start `kmeans` with inertia tracking, and `check_milestone()` for quick verification.
