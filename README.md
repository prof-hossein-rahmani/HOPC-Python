# HOPC-Python

Python implementation of **Histogram of Oriented Principal Components for Cross-View Action Recognition** (Rahmani et al., IEEE TPAMI, 2016), with C++ acceleration. Supports UWA3D II and MSR Gesture3D. Numerical results may differ from the original paper.

## Installation

Python 3, a C++ compiler available as `g++` (on macOS install Xcode Command Line Tools with `xcode-select --install`), and the dependencies below. Kernels compile automatically on first use. Linux and macOS are intended targets; Windows is not tested. Compiler/BLAS versions may affect numerical results.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

## Data preparation and experiments

Obtain datasets from their original distributors under their terms. No dataset files are included. Use fresh output directories for a new run; scripts resume existing outputs and do not check whether cached outputs match changed parameters.

### UWA3D II

Set `U` to the directory directly containing 1,070 MATLAB v7.3 depth files named `aXX_sXX_vXX.mat`, with HDF5 dataset `curFrame`.

```sh
U=/path/to/UWA3D-Depth
python -u extract_uwa_v2.py "$U" feat_u
python -u codebook_uwa.py "$U" feat_u codes_u
python -u evaluate_uwa.py "$U" feat_u codes_u results_u
```

Six training-view pairs, two separate held-out views per pair; 18 vocabularies across three local descriptor volumes. Results: `results_u/uwa3d_results.csv`.

### MSR Gesture3D

Set `G` to the directory directly containing MATLAB v7.3 files named `sub_depth_<subject>_<index>.mat` with HDF5 dataset `depth_part`. Three empty files are skipped, leaving 333 sequences. Labels are `(index-1)//3`.

```sh
G=/path/to/MSRGesture3D/gestureData
python -u extract_v2.py "$G" feat_g
python -u codebook_v2.py "$G" feat_g codes_g
python -u evaluate_v2.py "$G" feat_g codes_g results_g
```

Ten outer leave-one-subject-out folds; three geometries and four local variants give 120 vocabularies. Results: `results_g/summary.json`. Scripts support `--budget` (seconds); repeat until remaining work is zero. Use one process per output directory.

## Reported results (%)

### UWA3DII — Cross-view action recognition

| Method | TPAMI 2016 | HOPC-Python |
|---|---:|---:|
| Holistic HOPC | 31.80 | 49.30 |
| STK-D | 27.10 | 57.31 |
| Local HOPC | 44.00 | 64.85 |
| Local HOPC + STK-D | 52.20 | **72.67** |

### MSR Gesture3D — Leave-one-subject-out evaluation

| Method | TPAMI 2016 | HOPC-Python |
|---|---:|---:|
| Holistic HOPC | 96.20 | 95.70 |
| Local HOPC + STK-D | 93.60 | **95.80** |

Numerical results may differ from those reported in the original paper due to implementation choices and experimental configurations. For UWA3DII, inner validation shares codebooks and supervised feature selection across training views, and subject height estimation uses unlabelled sequences grouped by subject and camera, including held-out views.

### Multiscale extension

A multiscale extension of HOPC-Python is also available, achieving **78.43%** mean cross-view recognition accuracy on UWA3DII.

See the [MultiScale-HOPC branch](https://github.com/prof-hossein-rahmani/HOPC-Python/tree/multiscale) for methodology, source code and experimental results.

## Citation

Please cite Hossein Rahmani, Arif Mahmood, Du Q. Huynh and Ajmal Mian, *Histogram of Oriented Principal Components for Cross-View Action Recognition*, IEEE Transactions on Pattern Analysis and Machine Intelligence, 2016. See `CITATION.cff`.

## Licence

No software licence has been specified.
