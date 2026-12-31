# Machine Learning Projects

Two projects from the Introduction to Machine Learning course at ETH Zurich (spring 2026), cleaned up for this repository.

## 1. Image inpainting (PyTorch)

A neural network that fills in the missing center of handwritten digits.

![Input, output and original images](image-inpainting/examples.png)

- **Model:** a small U-Net-style CNN. The encoder shrinks the image to understand the whole digit, the decoder enlarges it again, and skip connections carry over the fine details.
- **Loss:** mean squared error, with most of the weight on the missing 8x8 patch.
- **Result:** on 5,000 unseen images, the error (RMSE) in the missing patch is 60.0 on the 0-255 pixel scale. Always filling in the average patch gives 109.3.
- **What I would improve:** the validation error was lowest around epoch 10 (57.8) and rose slightly afterwards, so the model starts to overfit. Stopping earlier would be faster and slightly better.

Code: [`image-inpainting/train.py`](image-inpainting/train.py)

## 2. Electricity price prediction (scikit-learn)

Predicts the Swiss electricity price from the season and the prices in nine other countries. The difficulty is the data: there are only 638 usable rows, and 23 % of the input values are missing.

- **Model:** Gaussian process regression with a Matérn kernel plus a noise term, which suits small datasets.
- **Missing values:** each gap is filled with the average of the five most similar rows (KNN imputation).

| Missing values filled with | R² | RMSE |
|---|---|---|
| Median of the column | 0.858 ± 0.036 | 1.04 |
| 5 nearest neighbors | **0.960 ± 0.011** | **0.55** |

10-fold cross-validation. For comparison, the prices have a standard deviation of 2.84.

**What I learned:** how the gaps were filled mattered a lot. Prices in different countries move together, so similar rows say much more about a missing value than the overall median.

Code: [`electricity-prices/predict.py`](electricity-prices/predict.py)

## Run it

```bash
pip install -r requirements.txt
python image-inpainting/train.py
python electricity-prices/predict.py path/to/train.csv
```

The first script downloads the public MNIST dataset. The results above were measured on the course's own set of digit images, so your numbers may differ slightly. The electricity data belongs to the course and is not included. The script expects a CSV file with a `season` column, a `price_CHF` column and one price column per other country.
