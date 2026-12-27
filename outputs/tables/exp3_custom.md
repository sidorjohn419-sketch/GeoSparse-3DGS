# Self-captured real scenes evaluation (Exp 3: New Data)

| Scene | Split | Method | PSNR↑ | SSIM↑ | LPIPS↓ | #GS↓ | FPS↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| desk1 | train_dense | b0_vanilla | 31.03 | 0.9665 | 0.0476 | 492167 | 517.8 |
| desk1 | train_sparse_10 | b0_vanilla | 27.85 | 0.9416 | 0.0681 | 371110 | 551.3 |
| desk1 | train_sparse_10 | ours_full | 28.15 | 0.9462 | 0.0596 | 358400 | 617.8 |
| desk2 | train_dense | b0_vanilla | 32.26 | 0.9493 | 0.0709 | 425831 | 589.5 |
| desk2 | train_sparse_10 | b0_vanilla | 27.36 | 0.9152 | 0.0999 | 302417 | 642.9 |
| desk2 | train_sparse_10 | ours_full | 29.07 | 0.9205 | 0.0907 | 312710 | 642.8 |
