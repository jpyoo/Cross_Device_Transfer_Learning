# Campaign results

Architectures: ['MIONet']. Seeds: [50, 51, 52]. Grid: 33×33 (= 129×129 solve subsampled ×4). Values are mean ± std over seeds.

Units: `rel_l2`, `B_R_rel_l2`, `B_Z_rel_l2`, `bc_error` (boundary-ring RMS / interior RMS) and `asymmetry` are ×100 (%); `axis_err_a` and `shafranov_err_a` are ×100 of the minor radius a = ε (i.e. % of a); `gs_residual_bulk` is the relative GS residual over interior nodes with a full interior stencil (ratio, not %); `div_B_rel` is ‖∇·B‖·a/‖B‖ (ratio) and sits at the finite-difference floor for reference and prediction alike.

## Source-task training (1,000 train / 200 test per device)
| arch   | mode        | device       |   n_seeds | rel_l2_pct   | ref_rel_l2_pct   |   params | gs_residual_bulk   | bc_error    | B_R_rel_l2   | axis_err_a   | shafranov_err_a   | asymmetry   |   epochs |   wall_s |
|:-------|:------------|:-------------|----------:|:-------------|:-----------------|---------:|:-------------------|:------------|:-------------|:-------------|:------------------|:------------|---------:|---------:|
| MIONet | Individual  | DIII_D_0     |         3 | 3.72 ± 0.10  | 10.86 ± 1.55     |   249728 | 0.41 ± 0.03        | 0.83 ± 0.03 | 7.58 ± 0.22  | 3.00 ± 0.35  | 2.17 ± 0.54       | 1.09 ± 0.09 |      150 |      371 |
| MIONet | Individual  | DIII_D_1     |         3 | 3.48 ± 0.07  | 6.70 ± 1.35      |   249728 | 0.40 ± 0.01        | 1.02 ± 0.11 | 6.76 ± 0.07  | 2.31 ± 0.34  | 1.58 ± 0.31       | 1.07 ± 0.11 |      143 |      354 |
| MIONet | Individual  | ITER         |         3 | 2.99 ± 0.09  | 10.25 ± 1.26     |   249728 | 0.42 ± 0.02        | 1.04 ± 0.01 | 6.80 ± 0.14  | 2.75 ± 0.12  | 1.80 ± 0.22       | 1.02 ± 0.08 |      148 |      365 |
| MIONet | Individual  | ITER_reactor |         3 | 3.66 ± 0.11  | 5.87 ± 1.24      |   249728 | 0.39 ± 0.01        | 1.02 ± 0.06 | 7.66 ± 0.46  | 3.90 ± 0.29  | 2.22 ± 0.27       | 1.12 ± 0.04 |      150 |      371 |
| MIONet | Individual  | NSTX         |         3 | 5.10 ± 0.19  | 8.70 ± 1.68      |   249728 | 0.36 ± 0.02        | 0.89 ± 0.07 | 9.20 ± 0.34  | 3.23 ± 0.61  | 1.33 ± 0.12       | 1.19 ± 0.15 |      140 |      347 |
| MIONet | Multi-Head  | DIII_D_0     |         3 | 3.66 ± 0.02  |                  |   579968 | 0.53 ± 0.02        | 1.73 ± 0.10 | 8.06 ± 0.20  | 3.19 ± 0.17  | 2.12 ± 0.08       | 1.45 ± 0.08 |      150 |     1873 |
| MIONet | Multi-Head  | DIII_D_1     |         3 | 3.16 ± 0.18  |                  |   579968 | 0.45 ± 0.01        | 1.68 ± 0.02 | 7.30 ± 0.24  | 2.54 ± 0.30  | 1.73 ± 0.12       | 1.36 ± 0.05 |      150 |     1873 |
| MIONet | Multi-Head  | ITER         |         3 | 3.08 ± 0.09  |                  |   579968 | 0.47 ± 0.01        | 1.79 ± 0.12 | 7.62 ± 0.14  | 3.27 ± 0.40  | 2.21 ± 0.17       | 1.51 ± 0.08 |      150 |     1873 |
| MIONet | Multi-Head  | ITER_reactor |         3 | 3.52 ± 0.07  |                  |   579968 | 0.60 ± 0.02        | 2.04 ± 0.24 | 8.96 ± 0.57  | 3.73 ± 1.15  | 1.85 ± 0.21       | 1.73 ± 0.07 |      150 |     1873 |
| MIONet | Multi-Head  | NSTX         |         3 | 5.39 ± 0.15  |                  |   579968 | 0.62 ± 0.02        | 1.79 ± 0.35 | 12.63 ± 0.12 | 3.88 ± 0.65  | 2.33 ± 0.22       | 1.93 ± 0.18 |      150 |     1873 |
| MIONet | Single-Head | DIII_D_0     |         3 | 4.12 ± 0.31  |                  |   249728 | 0.58 ± 0.05        | 2.47 ± 0.57 | 8.96 ± 0.43  | 2.63 ± 0.21  | 1.62 ± 0.32       | 1.62 ± 0.10 |      150 |     1902 |
| MIONet | Single-Head | DIII_D_1     |         3 | 4.11 ± 0.27  |                  |   249728 | 0.61 ± 0.06        | 3.13 ± 0.05 | 10.27 ± 0.65 | 2.11 ± 0.23  | 1.44 ± 0.10       | 1.51 ± 0.14 |      150 |     1902 |
| MIONet | Single-Head | ITER         |         3 | 3.86 ± 0.23  |                  |   249728 | 0.52 ± 0.02        | 3.08 ± 0.19 | 8.69 ± 0.26  | 2.42 ± 0.17  | 1.47 ± 0.23       | 1.92 ± 0.18 |      150 |     1902 |
| MIONet | Single-Head | ITER_reactor |         3 | 5.00 ± 0.43  |                  |   249728 | 0.88 ± 0.16        | 3.27 ± 0.59 | 14.78 ± 1.56 | 7.60 ± 1.37  | 2.63 ± 0.54       | 2.09 ± 0.30 |      150 |     1902 |
| MIONet | Single-Head | NSTX         |         3 | 5.88 ± 0.21  |                  |   249728 | 0.68 ± 0.01        | 2.25 ± 0.23 | 14.31 ± 0.61 | 6.33 ± 0.31  | 3.39 ± 0.20       | 2.30 ± 0.19 |      150 |     1902 |

## Reference floors (the exact field's own metrics at this grid)
| device             |   grid |   gs_residual |   gs_residual_bulk |   bc_error |   asymmetry |   div_B_rel |
|:-------------------|-------:|--------------:|-------------------:|-----------:|------------:|------------:|
| DIII_D_0           |     33 |      0.887429 |          0.0174992 |          0 |           0 | 1.50162e-15 |
| DIII_D_1           |     33 |      0.666506 |          0.010855  |          0 |           0 | 1.49194e-15 |
| DIII_D_ITER_Like_0 |     33 |      0.980864 |          0.0217827 |          0 |           0 | 2.0308e-15  |
| ITER               |     33 |      0.856639 |          0.0173418 |          0 |           0 | 1.53634e-15 |
| ITER_reactor       |     33 |      0.916563 |          0.0274644 |          0 |           0 | 1.3355e-15  |
| KSTAR              |     33 |      0.741903 |          0.0203895 |          0 |           0 | 1.47105e-15 |
| NSTX               |     33 |      0.780335 |          0.0138638 |          0 |           0 | 1.09923e-15 |
| Spheromak          |     33 |      0.68737  |          0.0135846 |          0 |           0 | 1.70041e-15 |

## Zero-shot: paper's test-set-selected best source vs. selection-free mean over sources (random-head protocol)
| arch   | target             |   n_seeds | best_source           |   best_rel_l2_pct |   mean_over_sources_pct |
|:-------|:-------------------|----------:|:----------------------|------------------:|------------------------:|
| MIONet | DIII_D_ITER_Like_0 |         3 | DIII_D_1,ITER,NSTX    |             99.23 |                   99.9  |
| MIONet | KSTAR              |         3 | DIII_D_0,ITER_reactor |             98.18 |                   99.64 |
| MIONet | Spheromak          |         3 | ITER,NSTX             |             99.9  |                  100    |

## Transfer (rows 2, 5, 7): relative L2 by target × strategy × budget
| arch   | target             | strategy_label                           |   budget |   n_seeds | rel_l2_pct      |   n_trainable |   wall_s | gs_residual_bulk   | bc_error       | B_R_rel_l2    | axis_err_a        | asymmetry     |
|:-------|:-------------------|:-----------------------------------------|---------:|----------:|:----------------|--------------:|---------:|:-------------------|:---------------|:--------------|:------------------|:--------------|
| MIONet | DIII_D_ITER_Like_0 | Full fine-tuning                         |        0 |         3 | 44.25 ± 6.23    |        249728 |      0   | 0.59 ± 0.10        | 31.56 ± 10.25  | 32.96 ± 15.82 | 5.11 ± 1.58       | 1.74 ± 0.33   |
| MIONet | DIII_D_ITER_Like_0 | Full fine-tuning                         |       10 |         3 | 84.17 ± 3.66    |        249728 |     27.5 | 0.99 ± 0.02        | 95.49 ± 7.32   | 95.89 ± 5.91  | 1151.37 ± 1420.18 | 6.57 ± 1.21   |
| MIONet | DIII_D_ITER_Like_0 | Full fine-tuning                         |      100 |         3 | 12.36 ± 1.91    |        249728 |     46.5 | 0.83 ± 0.08        | 3.96 ± 1.89    | 24.18 ± 5.03  | 9.81 ± 0.64       | 4.09 ± 0.78   |
| MIONet | DIII_D_ITER_Like_0 | Full fine-tuning                         |     1000 |         3 | 3.29 ± 0.19     |        249728 |    243.7 | 0.53 ± 0.10        | 0.44 ± 0.18    | 8.39 ± 1.29   | 2.82 ± 0.47       | 0.89 ± 0.16   |
| MIONet | DIII_D_ITER_Like_0 | Individual (frozen backbone + new head)  |        0 |         3 | 99.58 ± 0.60    |         82560 |      0   | 1.00 ± 0.00        | 94.02 ± 17.78  | 100.10 ± 0.08 | 306.48 ± 333.11   | 28.95 ± 4.64  |
| MIONet | DIII_D_ITER_Like_0 | Individual (frozen backbone + new head)  |       10 |         3 | 26.86 ± 14.66   |         82560 |     28   | 0.76 ± 0.08        | 21.90 ± 17.64  | 38.04 ± 15.08 | 10.58 ± 1.07      | 5.06 ± 1.55   |
| MIONet | DIII_D_ITER_Like_0 | Individual (frozen backbone + new head)  |      100 |         3 | 11.94 ± 5.33    |         82560 |     41.3 | 0.86 ± 0.08        | 10.71 ± 4.59   | 25.09 ± 6.97  | 5.36 ± 1.39       | 7.39 ± 5.53   |
| MIONet | DIII_D_ITER_Like_0 | Individual (frozen backbone + new head)  |     1000 |         3 | 6.95 ± 2.96     |         82560 |    164.2 | 0.92 ± 0.18        | 6.61 ± 2.50    | 17.67 ± 6.68  | 4.49 ± 1.74       | 5.78 ± 3.81   |
| MIONet | DIII_D_ITER_Like_0 | Individual, own head (genuine zero-shot) |        0 |         3 | 279.40 ± 349.79 |         82560 |      0   | 0.55 ± 0.09        | 46.62 ± 31.88  | 42.25 ± 11.11 | 20.88 ± 22.21     | 1.03 ± 0.12   |
| MIONet | DIII_D_ITER_Like_0 | Individual, own head (genuine zero-shot) |       10 |         3 | 32.03 ± 15.86   |         82560 |     29.1 | 0.71 ± 0.04        | 26.75 ± 17.70  | 41.44 ± 16.62 | 10.29 ± 0.78      | 6.35 ± 3.24   |
| MIONet | DIII_D_ITER_Like_0 | Individual, own head (genuine zero-shot) |      100 |         3 | 12.84 ± 6.25    |         82560 |     41.1 | 0.80 ± 0.03        | 11.29 ± 5.25   | 25.74 ± 6.40  | 6.34 ± 2.94       | 6.24 ± 4.00   |
| MIONet | DIII_D_ITER_Like_0 | Individual, own head (genuine zero-shot) |     1000 |         3 | 6.91 ± 2.99     |         82560 |    164.4 | 0.93 ± 0.22        | 6.64 ± 2.67    | 17.91 ± 7.20  | 4.97 ± 2.11       | 6.00 ± 4.24   |
| MIONet | DIII_D_ITER_Like_0 | Multi-Head backbone + new head           |        0 |         3 | 100.17 ± 0.60   |         82560 |      0   | 1.00 ± 0.00        | 107.87 ± 17.12 | 100.18 ± 0.03 | 156.44 ± 116.33   | 39.24 ± 16.59 |
| MIONet | DIII_D_ITER_Like_0 | Multi-Head backbone + new head           |       10 |         3 | 15.04 ± 0.42    |         82560 |     29.6 | 0.67 ± 0.03        | 8.51 ± 0.75    | 25.57 ± 1.00  | 9.50 ± 0.17       | 3.07 ± 0.19   |
| MIONet | DIII_D_ITER_Like_0 | Multi-Head backbone + new head           |      100 |         3 | 7.15 ± 0.11     |         82560 |     40.4 | 0.69 ± 0.02        | 6.89 ± 0.72    | 18.26 ± 0.36  | 4.60 ± 0.16       | 2.81 ± 0.20   |
| MIONet | DIII_D_ITER_Like_0 | Multi-Head backbone + new head           |     1000 |         3 | 3.90 ± 0.08     |         82560 |    163.2 | 0.75 ± 0.01        | 3.84 ± 0.04    | 12.05 ± 0.40  | 3.36 ± 0.55       | 2.56 ± 0.27   |
| MIONet | DIII_D_ITER_Like_0 | Partial backbone (last block + head)     |        0 |         3 | 44.25 ± 6.23    |        165120 |      0   | 0.59 ± 0.10        | 31.56 ± 10.25  | 32.96 ± 15.82 | 5.11 ± 1.58       | 1.74 ± 0.33   |
| MIONet | DIII_D_ITER_Like_0 | Partial backbone (last block + head)     |       10 |         3 | 27.96 ± 9.80    |        165120 |     29.3 | 0.94 ± 0.22        | 17.47 ± 13.41  | 35.43 ± 8.13  | 10.97 ± 1.77      | 5.34 ± 1.06   |
| MIONet | DIII_D_ITER_Like_0 | Partial backbone (last block + head)     |      100 |         3 | 8.98 ± 1.91     |        165120 |     40.6 | 0.61 ± 0.03        | 2.42 ± 0.65    | 17.58 ± 1.68  | 6.82 ± 2.96       | 2.38 ± 0.37   |
| MIONet | DIII_D_ITER_Like_0 | Partial backbone (last block + head)     |     1000 |         3 | 2.84 ± 0.21     |        165120 |    173.4 | 0.55 ± 0.01        | 0.65 ± 0.17    | 7.83 ± 0.34   | 2.54 ± 0.24       | 1.39 ± 0.07   |
| MIONet | DIII_D_ITER_Like_0 | Train from scratch on target budget      |       10 |         3 | 68.23 ± 22.52   |        249728 |     25   | 1.06 ± 0.11        | 68.91 ± 38.23  | 83.14 ± 19.96 | 37.83 ± 36.12     | 5.72 ± 3.44   |
| MIONet | DIII_D_ITER_Like_0 | Train from scratch on target budget      |      100 |         3 | 17.52 ± 6.28    |        249728 |     47.2 | 0.80 ± 0.06        | 9.89 ± 9.11    | 28.21 ± 7.18  | 10.34 ± 1.21      | 4.08 ± 1.47   |
| MIONet | DIII_D_ITER_Like_0 | Train from scratch on target budget      |     1000 |         3 | 10.21 ± 6.38    |        249728 |    246.6 | 0.59 ± 0.07        | 1.35 ± 0.65    | 15.55 ± 6.53  | 7.54 ± 3.25       | 0.98 ± 0.37   |
| MIONet | DIII_D_ITER_Like_0 | Single-Head backbone + new head          |        0 |         3 | 100.05 ± 0.16   |         82560 |      0   | 1.00 ± 0.00        | 106.79 ± 17.55 | 100.10 ± 0.07 | 168.54 ± 17.19    | 70.88 ± 31.21 |
| MIONet | DIII_D_ITER_Like_0 | Single-Head backbone + new head          |       10 |         3 | 17.66 ± 2.80    |         82560 |     29.8 | 0.69 ± 0.06        | 10.63 ± 2.75   | 26.93 ± 2.52  | 10.13 ± 0.59      | 5.67 ± 2.20   |
| MIONet | DIII_D_ITER_Like_0 | Single-Head backbone + new head          |      100 |         3 | 7.69 ± 0.71     |         82560 |     40.5 | 0.72 ± 0.03        | 7.69 ± 0.49    | 18.86 ± 1.71  | 4.19 ± 0.35       | 4.25 ± 0.05   |
| MIONet | DIII_D_ITER_Like_0 | Single-Head backbone + new head          |     1000 |         3 | 4.58 ± 0.14     |         82560 |    166.5 | 0.73 ± 0.07        | 4.54 ± 0.20    | 12.92 ± 0.73  | 3.08 ± 0.58       | 3.51 ± 0.11   |
| MIONet | DIII_D_ITER_Like_0 | Single-Head backbone + recycled head     |        0 |         3 | 44.25 ± 6.23    |         82560 |      0   | 0.59 ± 0.10        | 31.56 ± 10.25  | 32.96 ± 15.82 | 5.11 ± 1.58       | 1.74 ± 0.33   |
| MIONet | DIII_D_ITER_Like_0 | Single-Head backbone + recycled head     |       10 |         3 | 19.59 ± 1.26    |         82560 |     29.9 | 0.62 ± 0.01        | 12.27 ± 1.00   | 27.23 ± 1.42  | 9.55 ± 0.67       | 3.58 ± 0.44   |
| MIONet | DIII_D_ITER_Like_0 | Single-Head backbone + recycled head     |      100 |         3 | 8.10 ± 0.07     |         82560 |     40.1 | 0.75 ± 0.04        | 8.06 ± 0.18    | 20.20 ± 0.43  | 4.44 ± 0.32       | 3.85 ± 0.30   |
| MIONet | DIII_D_ITER_Like_0 | Single-Head backbone + recycled head     |     1000 |         3 | 4.59 ± 0.12     |         82560 |    166.8 | 0.72 ± 0.08        | 4.63 ± 0.20    | 12.93 ± 0.64  | 3.14 ± 0.57       | 3.50 ± 0.09   |
| MIONet | KSTAR              | Full fine-tuning                         |        0 |         3 | 86.67 ± 16.25   |        249728 |      0   | 0.57 ± 0.04        | 34.15 ± 2.64   | 39.74 ± 8.98  | 6.86 ± 0.94       | 3.19 ± 0.91   |
| MIONet | KSTAR              | Full fine-tuning                         |       10 |         3 | 69.95 ± 15.34   |        249728 |     30.1 | 1.13 ± 0.24        | 65.11 ± 28.58  | 89.20 ± 8.69  | 586.34 ± 815.85   | 14.65 ± 5.70  |
| MIONet | KSTAR              | Full fine-tuning                         |      100 |         3 | 17.07 ± 2.71    |        249728 |     48.3 | 0.83 ± 0.07        | 10.50 ± 3.44   | 32.39 ± 5.32  | 8.53 ± 0.68       | 4.84 ± 1.70   |
| MIONet | KSTAR              | Full fine-tuning                         |     1000 |         3 | 4.52 ± 0.24     |        249728 |    242.5 | 0.59 ± 0.04        | 1.02 ± 0.12    | 8.73 ± 0.73   | 4.02 ± 1.00       | 1.35 ± 0.16   |
| MIONet | KSTAR              | Individual (frozen backbone + new head)  |        0 |         3 | 99.38 ± 0.38    |         82560 |      0   | 1.00 ± 0.00        | 105.01 ± 10.43 | 99.91 ± 0.08  | 300.84 ± 228.92   | 66.59 ± 55.30 |
| MIONet | KSTAR              | Individual (frozen backbone + new head)  |       10 |         3 | 27.72 ± 1.64    |         82560 |     28.8 | 0.65 ± 0.03        | 23.60 ± 2.79   | 34.45 ± 3.77  | 8.60 ± 0.87       | 10.41 ± 1.99  |
| MIONet | KSTAR              | Individual (frozen backbone + new head)  |      100 |         3 | 13.57 ± 1.50    |         82560 |     43.1 | 0.87 ± 0.10        | 11.70 ± 1.26   | 26.79 ± 2.59  | 7.68 ± 3.33       | 7.86 ± 2.12   |
| MIONet | KSTAR              | Individual (frozen backbone + new head)  |     1000 |         3 | 9.01 ± 0.74     |         82560 |    164   | 0.93 ± 0.09        | 8.31 ± 0.34    | 20.34 ± 1.68  | 5.28 ± 0.92       | 7.32 ± 0.61   |
| MIONet | KSTAR              | Individual, own head (genuine zero-shot) |        0 |         3 | 472.44 ± 140.52 |         82560 |      0   | 0.53 ± 0.03        | 67.75 ± 9.40   | 83.94 ± 5.93  | 22.68 ± 4.49      | 0.96 ± 0.13   |
| MIONet | KSTAR              | Individual, own head (genuine zero-shot) |       10 |         3 | 36.21 ± 2.88    |         82560 |     28.4 | 0.67 ± 0.02        | 37.43 ± 3.01   | 46.16 ± 3.69  | 10.68 ± 5.26      | 10.24 ± 1.11  |
| MIONet | KSTAR              | Individual, own head (genuine zero-shot) |      100 |         3 | 14.05 ± 1.21    |         82560 |     42   | 0.87 ± 0.08        | 11.92 ± 0.93   | 27.17 ± 2.31  | 6.73 ± 0.90       | 8.07 ± 0.79   |
| MIONet | KSTAR              | Individual, own head (genuine zero-shot) |     1000 |         3 | 8.95 ± 0.94     |         82560 |    162.1 | 0.93 ± 0.10        | 8.02 ± 0.65    | 20.23 ± 2.04  | 5.18 ± 0.96       | 7.49 ± 0.63   |
| MIONet | KSTAR              | Multi-Head backbone + new head           |        0 |         3 | 99.54 ± 1.03    |         82560 |      0   | 1.00 ± 0.00        | 85.23 ± 7.02   | 99.96 ± 0.39  | 90.35 ± 62.13     | 60.63 ± 32.96 |
| MIONet | KSTAR              | Multi-Head backbone + new head           |       10 |         3 | 25.45 ± 5.54    |         82560 |     29.7 | 0.65 ± 0.06        | 23.76 ± 6.43   | 32.38 ± 3.93  | 8.92 ± 1.68       | 6.69 ± 2.06   |
| MIONet | KSTAR              | Multi-Head backbone + new head           |      100 |         3 | 11.99 ± 0.71    |         82560 |     41.6 | 0.83 ± 0.09        | 11.72 ± 0.67   | 24.89 ± 1.87  | 4.66 ± 1.23       | 5.32 ± 0.11   |
| MIONet | KSTAR              | Multi-Head backbone + new head           |     1000 |         3 | 7.55 ± 0.22     |         82560 |    162.9 | 0.87 ± 0.06        | 7.78 ± 0.30    | 18.23 ± 1.16  | 4.48 ± 1.07       | 5.72 ± 0.32   |
| MIONet | KSTAR              | Partial backbone (last block + head)     |        0 |         3 | 86.67 ± 16.25   |        165120 |      0   | 0.57 ± 0.04        | 34.15 ± 2.64   | 39.74 ± 8.98  | 6.86 ± 0.94       | 3.19 ± 0.91   |
| MIONet | KSTAR              | Partial backbone (last block + head)     |       10 |         3 | 41.06 ± 2.51    |        165120 |     29.8 | 0.65 ± 0.02        | 36.58 ± 2.31   | 46.52 ± 3.97  | 9.72 ± 2.21       | 11.94 ± 2.42  |
| MIONet | KSTAR              | Partial backbone (last block + head)     |      100 |         3 | 12.48 ± 0.23    |        165120 |     41.4 | 0.68 ± 0.04        | 6.81 ± 0.29    | 23.99 ± 0.82  | 7.71 ± 0.49       | 3.34 ± 0.09   |
| MIONet | KSTAR              | Partial backbone (last block + head)     |     1000 |         3 | 4.14 ± 0.42     |        165120 |    171.5 | 0.69 ± 0.06        | 1.70 ± 0.24    | 10.14 ± 1.45  | 4.71 ± 0.59       | 2.34 ± 0.24   |
| MIONet | KSTAR              | Train from scratch on target budget      |       10 |         3 | 71.28 ± 15.56   |        249728 |     30.6 | 0.91 ± 0.10        | 73.44 ± 23.43  | 78.60 ± 21.52 | 385.48 ± 530.34   | 6.65 ± 3.61   |
| MIONet | KSTAR              | Train from scratch on target budget      |      100 |         3 | 15.47 ± 1.56    |        249728 |     49.1 | 0.88 ± 0.09        | 9.30 ± 2.09    | 32.51 ± 2.30  | 9.76 ± 1.17       | 7.25 ± 1.86   |
| MIONet | KSTAR              | Train from scratch on target budget      |     1000 |         3 | 10.75 ± 6.51    |        249728 |    236.6 | 0.69 ± 0.04        | 1.40 ± 0.32    | 17.18 ± 8.30  | 6.99 ± 1.59       | 1.33 ± 0.12   |
| MIONet | KSTAR              | Single-Head backbone + new head          |        0 |         3 | 99.67 ± 0.65    |         82560 |      0   | 1.00 ± 0.00        | 94.41 ± 2.73   | 99.96 ± 0.08  | 135.42 ± 91.81    | 67.25 ± 48.92 |
| MIONet | KSTAR              | Single-Head backbone + new head          |       10 |         3 | 31.23 ± 5.17    |         82560 |     30.3 | 0.64 ± 0.02        | 28.37 ± 6.74   | 37.88 ± 6.54  | 8.61 ± 1.02       | 10.33 ± 3.09  |
| MIONet | KSTAR              | Single-Head backbone + new head          |      100 |         3 | 12.46 ± 0.90    |         82560 |     42.1 | 0.79 ± 0.04        | 11.46 ± 0.95   | 25.47 ± 1.79  | 7.12 ± 0.53       | 6.56 ± 0.53   |
| MIONet | KSTAR              | Single-Head backbone + new head          |     1000 |         3 | 7.70 ± 0.57     |         82560 |    163.2 | 0.91 ± 0.01        | 7.46 ± 0.62    | 18.01 ± 1.50  | 4.47 ± 1.25       | 6.97 ± 0.32   |
| MIONet | KSTAR              | Single-Head backbone + recycled head     |        0 |         3 | 86.67 ± 16.25   |         82560 |      0   | 0.57 ± 0.04        | 34.15 ± 2.64   | 39.74 ± 8.98  | 6.86 ± 0.94       | 3.19 ± 0.91   |
| MIONet | KSTAR              | Single-Head backbone + recycled head     |       10 |         3 | 35.16 ± 5.09    |         82560 |     29.8 | 0.65 ± 0.02        | 33.47 ± 7.02   | 41.83 ± 4.51  | 10.77 ± 5.73      | 8.88 ± 2.50   |
| MIONet | KSTAR              | Single-Head backbone + recycled head     |      100 |         3 | 12.86 ± 0.68    |         82560 |     42   | 0.80 ± 0.03        | 11.51 ± 0.51   | 25.30 ± 1.34  | 7.22 ± 1.05       | 6.53 ± 0.81   |
| MIONet | KSTAR              | Single-Head backbone + recycled head     |     1000 |         3 | 7.70 ± 0.61     |         82560 |    165.8 | 0.90 ± 0.01        | 7.41 ± 0.66    | 17.98 ± 1.63  | 4.38 ± 1.26       | 7.00 ± 0.34   |
| MIONet | Spheromak          | Full fine-tuning                         |        0 |         3 | 37.65 ± 1.48    |        249728 |      0   | 1.25 ± 0.24        | 28.58 ± 0.30   | 51.07 ± 5.95  | 13.36 ± 8.37      | 5.17 ± 1.70   |
| MIONet | Spheromak          | Full fine-tuning                         |       10 |         3 | 61.52 ± 4.43    |        249728 |     29.6 | 0.98 ± 0.20        | 37.20 ± 15.65  | 79.30 ± 6.90  | 24.34 ± 6.40      | 22.06 ± 8.14  |
| MIONet | Spheromak          | Full fine-tuning                         |      100 |         3 | 23.16 ± 2.30    |        249728 |     48.4 | 0.76 ± 0.01        | 8.59 ± 3.78    | 35.28 ± 4.24  | 13.13 ± 1.30      | 5.66 ± 1.14   |
| MIONet | Spheromak          | Full fine-tuning                         |     1000 |         3 | 6.47 ± 0.47     |        249728 |    250.2 | 0.46 ± 0.05        | 0.62 ± 0.26    | 12.30 ± 0.66  | 2.26 ± 0.53       | 1.21 ± 0.34   |
| MIONet | Spheromak          | Individual (frozen backbone + new head)  |        0 |         3 | 99.94 ± 0.03    |         82560 |      0   | 1.00 ± 0.00        | 113.56 ± 7.34  | 100.01 ± 0.01 | 129.18 ± 30.80    | 47.24 ± 11.55 |
| MIONet | Spheromak          | Individual (frozen backbone + new head)  |       10 |         3 | 36.72 ± 6.96    |         82560 |     28.7 | 1.05 ± 0.10        | 27.79 ± 8.54   | 46.19 ± 7.09  | 16.43 ± 2.55      | 13.23 ± 4.58  |
| MIONet | Spheromak          | Individual (frozen backbone + new head)  |      100 |         3 | 21.27 ± 4.93    |         82560 |     43   | 1.68 ± 0.49        | 18.13 ± 4.22   | 41.26 ± 10.73 | 7.76 ± 2.00       | 11.42 ± 3.48  |
| MIONet | Spheromak          | Individual (frozen backbone + new head)  |     1000 |         3 | 14.77 ± 2.82    |         82560 |    171.7 | 2.01 ± 0.54        | 13.64 ± 2.68   | 43.09 ± 12.42 | 6.94 ± 2.61       | 10.92 ± 2.43  |
| MIONet | Spheromak          | Individual, own head (genuine zero-shot) |        0 |         3 | 79.18 ± 25.48   |         82560 |      0   | 0.82 ± 0.02        | 16.59 ± 8.58   | 84.85 ± 17.07 | 23.24 ± 8.91      | 12.93 ± 7.64  |
| MIONet | Spheromak          | Individual, own head (genuine zero-shot) |       10 |         3 | 35.69 ± 5.07    |         82560 |     29.7 | 1.15 ± 0.08        | 26.72 ± 7.32   | 45.70 ± 6.73  | 15.27 ± 1.65      | 12.00 ± 3.55  |
| MIONet | Spheromak          | Individual, own head (genuine zero-shot) |      100 |         3 | 21.50 ± 4.86    |         82560 |     41.7 | 1.68 ± 0.45        | 18.66 ± 4.16   | 42.92 ± 10.26 | 8.08 ± 1.85       | 11.82 ± 3.51  |
| MIONet | Spheromak          | Individual, own head (genuine zero-shot) |     1000 |         3 | 14.78 ± 2.96    |         82560 |    170.1 | 2.03 ± 0.54        | 13.67 ± 2.85   | 43.40 ± 12.13 | 7.12 ± 2.73       | 10.86 ± 2.26  |
| MIONet | Spheromak          | Multi-Head backbone + new head           |        0 |         3 | 100.01 ± 0.03   |         82560 |      0   | 1.00 ± 0.00        | 106.91 ± 11.75 | 100.00 ± 0.04 | 124.28 ± 45.13    | 51.87 ± 15.21 |
| MIONet | Spheromak          | Multi-Head backbone + new head           |       10 |         3 | 28.89 ± 1.50    |         82560 |     29.7 | 1.21 ± 0.10        | 16.75 ± 0.55   | 42.09 ± 3.83  | 12.61 ± 0.36      | 7.02 ± 0.67   |
| MIONet | Spheromak          | Multi-Head backbone + new head           |      100 |         3 | 15.41 ± 0.44    |         82560 |     41.9 | 1.34 ± 0.08        | 11.81 ± 0.65   | 30.76 ± 0.42  | 6.41 ± 1.07       | 7.66 ± 1.69   |
| MIONet | Spheromak          | Multi-Head backbone + new head           |     1000 |         3 | 10.80 ± 0.59    |         82560 |    169.2 | 1.61 ± 0.11        | 9.28 ± 1.17    | 30.80 ± 2.48  | 4.57 ± 0.44       | 7.49 ± 0.88   |
| MIONet | Spheromak          | Partial backbone (last block + head)     |        0 |         3 | 37.65 ± 1.48    |        165120 |      0   | 1.25 ± 0.24        | 28.58 ± 0.30   | 51.07 ± 5.95  | 13.36 ± 8.37      | 5.17 ± 1.70   |
| MIONet | Spheromak          | Partial backbone (last block + head)     |       10 |         3 | 35.17 ± 0.57    |        165120 |     30.1 | 0.93 ± 0.04        | 17.67 ± 1.77   | 47.61 ± 1.57  | 21.38 ± 2.19      | 7.69 ± 3.10   |
| MIONet | Spheromak          | Partial backbone (last block + head)     |      100 |         3 | 14.70 ± 0.53    |        165120 |     41.6 | 0.70 ± 0.07        | 6.54 ± 1.63    | 25.37 ± 1.27  | 5.42 ± 0.55       | 4.91 ± 0.64   |
| MIONet | Spheromak          | Partial backbone (last block + head)     |     1000 |         3 | 6.25 ± 0.44     |        165120 |    176.7 | 0.49 ± 0.02        | 1.10 ± 0.15    | 12.23 ± 0.75  | 2.32 ± 0.39       | 1.76 ± 0.06   |
| MIONet | Spheromak          | Train from scratch on target budget      |       10 |         3 | 61.32 ± 19.04   |        249728 |     26.1 | 1.09 ± 0.08        | 44.90 ± 33.82  | 81.58 ± 15.71 | 61.82 ± 54.28     | 11.65 ± 4.34  |
| MIONet | Spheromak          | Train from scratch on target budget      |      100 |         3 | 23.43 ± 5.10    |        249728 |     48.9 | 0.82 ± 0.19        | 9.83 ± 6.93    | 34.73 ± 7.73  | 10.50 ± 3.66      | 4.47 ± 2.39   |
| MIONet | Spheromak          | Train from scratch on target budget      |     1000 |         3 | 6.68 ± 0.36     |        249728 |    250.4 | 0.51 ± 0.01        | 0.89 ± 0.15    | 13.82 ± 1.01  | 2.88 ± 0.41       | 1.13 ± 0.17   |
| MIONet | Spheromak          | Single-Head backbone + new head          |        0 |         3 | 99.86 ± 0.21    |         82560 |      0   | 1.00 ± 0.00        | 96.67 ± 6.62   | 100.03 ± 0.03 | 219.09 ± 141.05   | 30.68 ± 6.36  |
| MIONet | Spheromak          | Single-Head backbone + new head          |       10 |         3 | 26.51 ± 1.06    |         82560 |     30.7 | 1.26 ± 0.02        | 14.97 ± 0.99   | 39.55 ± 1.54  | 11.21 ± 0.81      | 7.56 ± 1.70   |
| MIONet | Spheromak          | Single-Head backbone + new head          |      100 |         3 | 15.36 ± 0.47    |         82560 |     42.3 | 1.36 ± 0.09        | 12.79 ± 0.88   | 32.28 ± 1.62  | 7.04 ± 0.07       | 7.65 ± 0.50   |
| MIONet | Spheromak          | Single-Head backbone + new head          |     1000 |         3 | 10.33 ± 0.45    |         82560 |    170.4 | 1.59 ± 0.15        | 9.53 ± 0.94    | 31.72 ± 1.31  | 4.25 ± 0.35       | 7.01 ± 0.40   |
| MIONet | Spheromak          | Single-Head backbone + recycled head     |        0 |         3 | 37.65 ± 1.48    |         82560 |      0   | 1.25 ± 0.24        | 28.58 ± 0.30   | 51.07 ± 5.95  | 13.36 ± 8.37      | 5.17 ± 1.70   |
| MIONet | Spheromak          | Single-Head backbone + recycled head     |       10 |         3 | 28.09 ± 1.88    |         82560 |     30.4 | 1.31 ± 0.18        | 16.83 ± 1.43   | 39.92 ± 2.10  | 12.19 ± 1.56      | 8.21 ± 2.05   |
| MIONet | Spheromak          | Single-Head backbone + recycled head     |      100 |         3 | 15.35 ± 0.73    |         82560 |     41.7 | 1.36 ± 0.12        | 12.72 ± 0.99   | 32.57 ± 1.39  | 6.42 ± 0.15       | 7.75 ± 0.45   |
| MIONet | Spheromak          | Single-Head backbone + recycled head     |     1000 |         3 | 10.37 ± 0.54    |         82560 |    170.1 | 1.58 ± 0.14        | 9.51 ± 1.12    | 31.58 ± 0.86  | 4.00 ± 0.51       | 7.00 ± 0.34   |

## Architecture ranking (row 10): best per cell, `separated` = gap exceeds the sum of the two stds
_no data yet_

## Model size and adaptation cost (row 7)
| arch   |   total_params |   head_params |   partial_params |   source_train_wall_s |   xfer_wall_s_N10 |   xfer_wall_s_N1000 |   full_ft_wall_s_N1000 |
|:-------|---------------:|--------------:|-----------------:|----------------------:|------------------:|--------------------:|-----------------------:|
| MIONet |         249728 |         82560 |           165120 |                   362 |                30 |               167.6 |                  245.5 |

## POD reduced-basis control (row 7): `projection_pct` is the floor no regressor can beat on that basis (deterministic, no seeds)
| setting   | device             | basis          |    N | regressor   |   rank |   projection_pct |   rel_l2_pct |   gs_residual_bulk |   B_R_pct |   axis_err_a_pct |
|:----------|:-------------------|:---------------|-----:|:------------|-------:|-----------------:|-------------:|-------------------:|----------:|-----------------:|
| source    | NSTX               | own (1000)     | 1000 | linear      |      4 |             2.19 |        15.01 |              0.23  |     19.64 |             3.08 |
| source    | NSTX               | own (1000)     | 1000 | krr         |      4 |             2.19 |         3.1  |              0.135 |      7.99 |             2.05 |
| source    | ITER               | own (1000)     | 1000 | linear      |      3 |             1.28 |         8.56 |              0.157 |     12.27 |             1.96 |
| source    | ITER               | own (1000)     | 1000 | krr         |      3 |             1.28 |         1.74 |              0.095 |      4.26 |             1.71 |
| source    | DIII_D_0           | own (1000)     | 1000 | linear      |      4 |             1.29 |         9.45 |              0.17  |     12.72 |             2.17 |
| source    | DIII_D_0           | own (1000)     | 1000 | krr         |      4 |             1.29 |         2.1  |              0.102 |      4.68 |             1.3  |
| source    | DIII_D_1           | own (1000)     | 1000 | linear      |      3 |             1.44 |         8.75 |              0.156 |     11.74 |             2.19 |
| source    | DIII_D_1           | own (1000)     | 1000 | krr         |      3 |             1.44 |         1.77 |              0.097 |      4.06 |             1.48 |
| source    | ITER_reactor       | own (1000)     | 1000 | linear      |      4 |             1.51 |        11.04 |              0.19  |     16.72 |             2.34 |
| source    | ITER_reactor       | own (1000)     | 1000 | krr         |      4 |             1.51 |         2.18 |              0.114 |      5.29 |             2.17 |
| transfer  | Spheromak          | pooled sources |   10 | linear      |      3 |            10.82 |        22.47 |              0.501 |     32.05 |             8.44 |
| transfer  | Spheromak          | pooled sources |   10 | krr         |      3 |            10.82 |        34.11 |              0.561 |     38.27 |            10.71 |
| transfer  | Spheromak          | pooled sources |  100 | linear      |      3 |            10.82 |        22.23 |              0.543 |     33.51 |             8.2  |
| transfer  | Spheromak          | pooled sources |  100 | krr         |      3 |            10.82 |        13.5  |              0.51  |     28.84 |             6.84 |
| transfer  | Spheromak          | pooled sources | 1000 | linear      |      3 |            10.82 |        21.3  |              0.538 |     33.74 |             7.76 |
| transfer  | Spheromak          | pooled sources | 1000 | krr         |      3 |            10.82 |        11.18 |              0.507 |     28.28 |             6.8  |
| transfer  | Spheromak          | own (1000)     | 1000 | linear      |      4 |             1.74 |        18.25 |              0.247 |     19.8  |             4.12 |
| transfer  | Spheromak          | own (1000)     | 1000 | krr         |      4 |             1.74 |         2.91 |              0.129 |      5.66 |             1.53 |
| transfer  | KSTAR              | pooled sources |   10 | linear      |      3 |            11.09 |        26.69 |              0.927 |     47.97 |            10.37 |
| transfer  | KSTAR              | pooled sources |   10 | krr         |      3 |            11.09 |        64.12 |              1.005 |     63.75 |            13.41 |
| transfer  | KSTAR              | pooled sources |  100 | linear      |      3 |            11.09 |        15.87 |              0.7   |     34.96 |             9.59 |
| transfer  | KSTAR              | pooled sources |  100 | krr         |      3 |            11.09 |        14.42 |              0.674 |     31.93 |             9.17 |
| transfer  | KSTAR              | pooled sources | 1000 | linear      |      3 |            11.09 |        15.54 |              0.691 |     34.25 |             9.43 |
| transfer  | KSTAR              | pooled sources | 1000 | krr         |      3 |            11.09 |        11.82 |              0.674 |     31.32 |             9    |
| transfer  | KSTAR              | own (1000)     | 1000 | linear      |      3 |             1.5  |         9.62 |              0.157 |     13.24 |             1.78 |
| transfer  | KSTAR              | own (1000)     | 1000 | krr         |      3 |             1.5  |         2.55 |              0.102 |      4.93 |             1.68 |
| transfer  | DIII_D_ITER_Like_0 | pooled sources |   10 | linear      |      3 |            10.06 |        14.71 |              0.921 |     28.37 |             6.82 |
| transfer  | DIII_D_ITER_Like_0 | pooled sources |   10 | krr         |      3 |            10.06 |        54.78 |              1.473 |     70.87 |             9.94 |
| transfer  | DIII_D_ITER_Like_0 | pooled sources |  100 | linear      |      3 |            10.06 |        14.58 |              0.914 |     27.1  |             4.9  |
| transfer  | DIII_D_ITER_Like_0 | pooled sources |  100 | krr         |      3 |            10.06 |        11.5  |              0.877 |     24.5  |             5.59 |
| transfer  | DIII_D_ITER_Like_0 | pooled sources | 1000 | linear      |      3 |            10.06 |        13.76 |              0.886 |     25.94 |             4.6  |
| transfer  | DIII_D_ITER_Like_0 | pooled sources | 1000 | krr         |      3 |            10.06 |        10.14 |              0.882 |     23.73 |             5.39 |
| transfer  | DIII_D_ITER_Like_0 | own (1000)     | 1000 | linear      |      4 |             0.98 |         8.55 |              0.164 |     10.55 |             2.15 |
| transfer  | DIII_D_ITER_Like_0 | own (1000)     | 1000 | krr         |      4 |             0.98 |         1.28 |              0.091 |      3.03 |             1.28 |

## Discretization statement: per-device mesh spacing (R0 = 1, a = ε)
| device             |   epsilon |   kappa |    delta |   grid |         dR |         dZ |   dR_over_a |   n_train |   n_test |   n_reference |
|:-------------------|----------:|--------:|---------:|-------:|-----------:|-----------:|------------:|----------:|---------:|--------------:|
| DIII_D_0           |  0.370161 | 1.55051 | 0.427296 |    129 | 0.00780808 | 0.0121065  |   0.0210937 |      1000 |      200 |           200 |
| DIII_D_0           |  0.370161 | 1.55051 | 0.427296 |     65 | 0.0156162  | 0.024213   |   0.0421875 |      1000 |      200 |           200 |
| DIII_D_0           |  0.370161 | 1.55051 | 0.427296 |     33 | 0.0312323  | 0.048426   |   0.084375  |      1000 |      200 |           200 |
| DIII_D_1           |  0.370283 | 1.59757 | 0.360779 |    129 | 0.00781067 | 0.0124781  |   0.0210937 |      1000 |      200 |           200 |
| DIII_D_1           |  0.370283 | 1.59757 | 0.360779 |     65 | 0.0156213  | 0.0249562  |   0.0421875 |      1000 |      200 |           200 |
| DIII_D_1           |  0.370283 | 1.59757 | 0.360779 |     33 | 0.0312427  | 0.0499124  |   0.084375  |      1000 |      200 |           200 |
| DIII_D_ITER_Like_0 |  0.352395 | 1.1679  | 0.08     |    129 | 0.00743334 | 0.0086814  |   0.0210938 |      1000 |      200 |           200 |
| DIII_D_ITER_Like_0 |  0.352395 | 1.1679  | 0.08     |     65 | 0.0148667  | 0.0173628  |   0.0421875 |      1000 |      200 |           200 |
| DIII_D_ITER_Like_0 |  0.352395 | 1.1679  | 0.08     |     33 | 0.0297334  | 0.0347256  |   0.084375  |      1000 |      200 |           200 |
| ITER               |  0.32     | 1.7     | 0.33     |    129 | 0.00675    | 0.011475   |   0.0210937 |      1000 |      200 |           200 |
| ITER               |  0.32     | 1.7     | 0.33     |     65 | 0.0135     | 0.02295    |   0.0421875 |      1000 |      200 |           200 |
| ITER               |  0.32     | 1.7     | 0.33     |     33 | 0.027      | 0.0459     |   0.084375  |      1000 |      200 |           200 |
| ITER_reactor       |  0.428524 | 1.98    | 0.216    |    129 | 0.00903918 | 0.0178976  |   0.0210938 |      1000 |      200 |           200 |
| ITER_reactor       |  0.428524 | 1.98    | 0.216    |     65 | 0.0180784  | 0.0357952  |   0.0421875 |      1000 |      200 |           200 |
| ITER_reactor       |  0.428524 | 1.98    | 0.216    |     33 | 0.0361567  | 0.0715903  |   0.084375  |      1000 |      200 |           200 |
| KSTAR              |  0.250643 | 1.81203 | 0.762869 |    129 | 0.005287   | 0.00958018 |   0.0210937 |      1000 |      200 |           200 |
| KSTAR              |  0.250643 | 1.81203 | 0.762869 |     65 | 0.010574   | 0.0191604  |   0.0421875 |      1000 |      200 |           200 |
| KSTAR              |  0.250643 | 1.81203 | 0.762869 |     33 | 0.021148   | 0.0383207  |   0.084375  |      1000 |      200 |           200 |
| NSTX               |  0.78     | 2       | 0.35     |    129 | 0.0164531  | 0.0329062  |   0.0210937 |      1000 |      200 |           200 |
| NSTX               |  0.78     | 2       | 0.35     |     65 | 0.0329062  | 0.0658125  |   0.0421875 |      1000 |      200 |           200 |
| NSTX               |  0.78     | 2       | 0.35     |     33 | 0.0658125  | 0.131625   |   0.084375  |      1000 |      200 |           200 |
| Spheromak          |  0.95     | 1       | 0.2      |    129 | 0.0200391  | 0.0200391  |   0.0210937 |      1000 |      200 |           200 |
| Spheromak          |  0.95     | 1       | 0.2      |     65 | 0.0400781  | 0.0400781  |   0.0421875 |      1000 |      200 |           200 |
| Spheromak          |  0.95     | 1       | 0.2      |     33 | 0.0801562  | 0.0801562  |   0.084375  |      1000 |      200 |           200 |
