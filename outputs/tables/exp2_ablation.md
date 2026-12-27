# Component ablation at 9 sparse views averaged across public scenes (Exp 2)

| Variant | PSNR↑ | SSIM↑ | LPIPS↓ | #GS↓ | VRAM(MB) | FPS↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0: Vanilla 3DGS | 21.80 | 0.8163 | 0.1682 | 310810 | 725 | 532.9 |
| B1: + Naive L1 Depth | 18.01 | 0.7179 | 0.3077 | 285353 | 692 | 689.8 |
| A1: + Pearson Depth | 23.84 | 0.8557 | 0.1229 | 317988 | 733 | 665.4 |
| A2: + Edge Smooth | 23.82 | 0.8573 | 0.1227 | 318563 | 736 | 678.6 |
| Ours: + Opacity/Aniso + Anneal | 23.83 | 0.8539 | 0.1256 | 305711 | 720 | 632.9 |
