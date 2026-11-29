# Tested environment

The mechanics integration was exercised on WSL Ubuntu, Python 3.12.13, with
separate CPU and CUDA 12.6 environments. The selected main recipes run on one
12 GiB NVIDIA RTX 3060. These are tested versions, not new package-wide pins.

| Dependency | Tested version |
|---|---|
| PyTorch | 2.13.0+cpu / 2.13.0+cu126 |
| PyTorch Geometric | 2.8.0 |
| torch_scatter | 2.1.2 |
| torch_sparse | 0.6.18 |
| torch_cluster | 1.6.3 |
| torch_spline_conv | 1.2.2 |
| pyg_lib | 0.8.0 matching PyTorch 2.13 and CPU/CUDA |
| NumPy | 2.4.6 |
| SciPy | 1.17.1 |
| scikit-learn | 1.7.2 |
| opencv-python-headless | 5.1.0.95 |
| mpi4py / Open MPI | 4.1.1 / 5.0.3 |
| ADIOS2 (MPI enabled) | 2.12.1 |

Install HydraGNN using its root installation instructions and select PyG
extension builds matching both the installed PyTorch version and compute
backend. The four torch_* extensions listed above were compiled from source
for these environments. A binary built for another PyTorch version is not a
compatible substitute. OpenCV is used only to segment phase-field geometries.

For reproduction, save the full installed environment and CUDA runtime
information together with the run outputs. The runners record package
versions, the source Git revision and hashes of the mechanics Python/config
files. Prepared PNA data records source inputs, partitions and normalization;
new checkpoints bind the prepared-data digest. FIP records partition,
preprocessing and graph-file digests and separates current, preparation and
published initialization hashes.

The default historical FIP path uses archived fitted transformations. Refitting
with current scikit-learn/SciPy preserves the fitting identities but can change
power-transform parameters. See the FIP README before pairing regenerated
preprocessing with an existing checkpoint.

Historical model replay and fresh training are different validation questions.
Strict replay measures prediction agreement using published weights. A fresh
training run follows the selected architecture, split, objective, schedule and
selection rule, but newer kernels and stochastic optimization can change its
trajectory. Compare physical metrics and record the actual selected epoch;
do not describe a completed fresh fit as a bitwise reproduction.


## Additional original FIP profile

A separate FIP check used Python 3.11.6, PyTorch 2.8.0 with CUDA 12.8,
PyG 2.6.1, NumPy 1.26.4, SciPy 1.14.1 and scikit-learn 1.5.1.
Using the current HydraGNN source, refitting repeat 0 / fold 0 reproduced
the archived estimator state, fitting statistics and transformed tensors
for all 940 SVEs exactly. Published-weight replay with this freshly fitted
preprocessing also passed the same strict prediction threshold.

This additional raw-data refit check covers one fold. The complete main-model
training and broad serial/MPI test coverage used the modern profile above.
Preserve the fitted preparation used by each training run when evaluating
its checkpoint.
