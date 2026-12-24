# MultiScale-HOPC — UWA3DII

Experimental extension of HOPC (Rahmani et al., IEEE TPAMI 2016). This snapshot preserves the scripts used for the reported December 2026 experiments. It is not the original paper implementation.

## What is MultiScale-HOPC?

Standard HOPC-Python uses a single base neighbourhood radius proportional to the estimated subject height. MultiScale-HOPC extends this approach by extracting complementary geometric and spatio-temporal information at four base radii: 5%, 10%, 15% and 20% of subject height.

Smaller neighbourhoods capture fine-grained local geometry, while larger neighbourhoods capture broader structural and motion information. Each base radius retains the local descriptor support multipliers of 1, 2 and 3; the new multiscale extension combines information across different **base radii**, rather than merely varying the support size within one base radius.

Local HOPC and the spatio-temporal keypoint descriptor (STK-D) are represented by separate histogram-intersection kernels at each radius. Kernels from selected radius groups are averaged within each descriptor family, and the resulting Local HOPC and STK-D kernels are combined using weighted fusion for SVM classification. The radius groups, fusion weight and SVM regularisation parameter are selected using the training views, allowing the two descriptor families to use different combinations of scales.

This approach achieves 78.43% mean cross-view recognition accuracy on UWA3DII, compared with 72.67% for HOPC-Python.

## Setup and reproduction

From the repository root, install Python dependencies (`python -m pip install -r requirements.txt`) and a C++ compiler. Download and unpack the depth ROI archive from [UWA3DII](https://huggingface.co/datasets/prof-hossein-rahmani/UWA3DII) into `UWA3D-Depth` (1070 sequences).

```sh
python -u extract_uwa_v2.py UWA3D-Depth feat_u
python -u codebook_uwa.py UWA3D-Depth feat_u codes_u
python -u evaluate_uwa.py UWA3D-Depth feat_u codes_u results_u
python -u experiment_uwa_radius.py extract
python -u experiment_uwa_radius.py codebook
python -u experiment_uwa_radius.py evaluate
python -u experiment_uwa_radius.py summary
python -u experiment_uwa_fusion.py
python -u experiment_uwa_fusion.py --summary-only
```

The baseline evaluation builds `libhik.so`. The radius experiment uses base radii 5%, 10%, 15%, 20% of estimated subject height, with local descriptor support multipliers 1, 2, 3. Fusion averages kernels across selected radius groups and tunes fusion weights and SVM C using the two training views. The two other views are held out for outer testing; all six training pairs are evaluated.

## Reported results (%)

| Method | TPAMI 2016 | HOPC-Python | MultiScale-HOPC* |
|---|---:|---:|---:|
| Holistic HOPC | 31.8 | 49.30 | 50.92 |
| STK-D | 27.1 | 57.31 | 65.90 |
| Local HOPC | 44.0 | 64.85 | 73.48 |
| Local HOPC + STK-D | 52.2 | 72.67 | 78.43 |

*Holistic is the best observed fixed radius, not a multiscale fusion result; the other latest results use training-view selection. These are user-run experimental results, not independently replicated here. Inner validation shares codebooks and supervised feature selection across training views; subject height estimation uses unlabelled sequences grouped by subject and camera, including held-out views. Results use a fixed vocabulary seed. Archived results are under `reported_results/`; they are intentionally separated from runtime caches so fresh runs do not silently skip evaluation.

Please cite the original HOPC paper using the repository's CITATION.cff and identify this experimental extension separately.
