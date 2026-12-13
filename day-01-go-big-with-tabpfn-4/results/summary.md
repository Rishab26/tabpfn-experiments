
**Flight arrival delay, Sept 2026 (regression)** — test set: 20,000 rows

| model | train rows | mae (95% CI) | rmse | wall time | server predict s | hardware |
|---|---:|---:|---:|---:|---:|---|
| LightGBM | 100,000 | 26.973 (26.358–27.608) | 53.839 | 0.0 min |  | Modal, 16 cores |
| LightGBM | 300,000 | 25.810 (25.201–26.457) | 53.841 | 0.1 min |  | Modal, 16 cores |
| LightGBM | 1,000,000 | 25.141 (24.535–25.814) | 53.696 | 0.2 min |  | Modal, 16 cores |
| LightGBM | 3,000,000 | 25.034 (24.445–25.698) | 53.900 | 1.0 min |  | Modal, 16 cores |
| LightGBM | 10,000,000 | 24.978 (24.365–25.655) | 53.995 | 6.3 min |  | Modal, 16 cores |
| TabPFN-3.5 | 100,000 | 24.384 (23.780–25.045) | 53.761 | 1.6 min | 4 | Prior Labs API |
| TabPFN-3.5 | 1,000,000 | 24.614 (24.023–25.304) | 54.502 | 3.4 min | 198 | Prior Labs API |
| TabPFN-4 | 100,000 | 24.657 (24.047–25.313) | 53.568 | 0.1 min | 3 | Prior Labs API |
| TabPFN-4 | 300,000 | 24.503 (23.883–25.174) | 53.617 | 0.2 min | 5 | Prior Labs API |
| TabPFN-4 | 1,000,000 | 24.721 (24.127–25.381) | 53.683 | 0.3 min | 13 | Prior Labs API |
| TabPFN-4 | 10,000,000 | 26.644 (25.951–27.389) | 59.235 | 6.0 min | 343 | Prior Labs API |
| TabPFN-4, median | 1,000,000 | 23.521 (22.873–24.234) | 55.727 | 0.3 min | 13 | Prior Labs API |
| TabPFN-4, median | 10,000,000 | 24.135 (23.467–24.911) | 58.253 | 6.0 min | 338 | Prior Labs API |

**Hard drive fails within 30 days, Aug 2026 (classification)** — test set: 100,000 rows

| model | train rows | roc_auc (95% CI) | pr_auc | wall time | server predict s | hardware |
|---|---:|---:|---:|---:|---:|---|
| LightGBM | 100,000 | 0.827 (0.804–0.850) | 0.047 | 0.1 min |  | Modal, 16 cores |
| LightGBM | 300,000 | 0.842 (0.821–0.862) | 0.047 | 0.1 min |  | Modal, 16 cores |
| LightGBM | 1,000,000 | 0.852 (0.831–0.871) | 0.054 | 0.2 min |  | Modal, 16 cores |
| LightGBM | 3,000,000 | 0.849 (0.830–0.868) | 0.056 | 0.3 min |  | Modal, 16 cores |
| LightGBM | 10,000,000 | 0.778 (0.755–0.801) | 0.055 | 0.4 min |  | Modal, 16 cores |
| LightGBM (tuned) | 100,000 | 0.876 (0.856–0.894) | 0.054 | 0.3 min |  | Modal, 16 cores |
| LightGBM (tuned) | 300,000 | 0.854 (0.833–0.875) | 0.050 | 0.5 min |  | Modal, 8 cores |
| LightGBM (tuned) | 1,000,000 | 0.894 (0.876–0.912) | 0.122 | 1.1 min |  | Modal, 8 cores |
| LightGBM (tuned) | 3,000,000 | 0.877 (0.857–0.896) | 0.103 | 5.7 min |  | Modal, 8 cores |
| LightGBM (tuned) | 10,000,000 | 0.876 (0.856–0.896) | 0.094 | 26.6 min |  | Modal, 8 cores |
| TabPFN-3.5 | 100,000 | 0.893 (0.875–0.911) | 0.066 | 0.2 min | 7 | Prior Labs API |
| TabPFN-3.5 | 1,000,000 | 0.899 (0.880–0.916) | 0.111 | 3.9 min | 225 | Prior Labs API |
| TabPFN-4 | 100,000 | 0.906 (0.889–0.923) | 0.085 | 0.1 min | 2 | Prior Labs API |
| TabPFN-4 | 300,000 | 0.908 (0.891–0.925) | 0.109 | 0.2 min | 6 | Prior Labs API |
| TabPFN-4 | 1,000,000 | 0.911 (0.894–0.928) | 0.130 | 0.4 min | 16 | Prior Labs API |
| TabPFN-4 | 10,000,000 | 0.918 (0.902–0.933) | 0.152 | 6.7 min | 328 | Prior Labs API |
