# Antenna Traffic Forecasting with Chronos-2

This project uses **Chronos-2**, a state-of-the-art time series foundation model by Amazon Science, to predict cellular antenna traffic in a French city.

## Project Overview
The goal of this project is to evaluate the zero-shot forecasting capabilities of the **Chronos-2** model on real-world antenna traffic data. We use weekly traffic measurements from 86 antenna sectors to predict the final known measurement and evaluate the performance using **Root Mean Square Error (RMSE)**.

### Key Features
- **Data Preprocessing**: Robust parsing of French date formats and automatic regularization of irregular weekly frequencies (7D intervals).
- **Foundation Model**: Leverages `chronos-2-small`, a transformer-based model pretrained on billions of time series points.
- **Evaluation**: Zero-shot prediction comparison with actual ground truth.
- **Visualizations**: Performance dashboard showing correlation, error distribution, and individual sector trends.

## Results
- **RMSE**: **5.1189 Mbps**
- The model shows strong zero-shot performance, accurately capturing seasonal trends and traffic magnitudes without any sector-specific training.

### Performance Dashboard
![Optimization Dashboard](optimization_dashboard.png)

*The dashboard shows the high correlation between actual and predicted values (top-left) and sample forecasts for the highest-traffic sectors.*

## How to Run

### Prerequisites
- Python 3.9+
- Dependencies: `pandas`, `numpy`, `torch`, `chronos-forecasting`, `matplotlib`, `seaborn`, `scikit-learn`, `openpyxl`.

### Installation
```bash
pip install chronos-forecasting torch pandas matplotlib seaborn scikit-learn openpyxl
```

### Usage
1. **Forecast & Evaluate**: Run the main forecasting script to generate predictions.
   ```bash
   python forecast_traffic.py
   ```
   This will generate `prediction_results.csv`.

2. **Visualize Results**: Run the visualization script to generate the performance dashboard.
   ```bash
   python visualize_results.py
   ```

## Rolling-origin benchmark (out of sample)

`forecast_traffic.py` scores one forecast per sector, for the last week of the data (1 January 2024, a holiday week). That is 86 points from a single week, with no baseline to compare against. `rolling_benchmark.py` replaces it with a walk-forward evaluation:

- **52 weekly forecast origins** (January to December 2023), expanding window, horizons of **1 and 4 weeks**.
- **No look-ahead:** at each origin a model sees only the weeks up to that origin. Missing weeks are interpolated inside that history only, never from later values, and the MASE scale comes from data before the first origin.
- **Models:** last-week naive, seasonal naive (52 weeks), ARIMA(1,1,1) refit per sector and per origin, and Chronos-2 zero-shot (median forecast). All models are scored on exactly the same (sector, week, horizon) points.
- **Metrics:** RMSE, MAE, MASE and the ratio to the naive RMSE, plus Diebold-Mariano tests of Chronos-2 against each baseline (Newey-West variance, Harvey small-sample correction).

```bash
pip install -r requirements.txt
python rolling_benchmark.py                  # full run, a few minutes on CPU
python rolling_benchmark.py --skip-chronos   # baselines only
```

Outputs go to `results/`: `summary.md` (tables), `summary.csv`, `dm_tests.csv`, `forecasts.csv` (every forecast) and `rolling_rmse.png` (cross-sector RMSE per week).

## Repository Structure
- `forecast_traffic.py`: Main pipeline for loading data, cleaning, and model inference.
- `visualize_results.py`: Script to generate the performance dashboard and plots.
- `rolling_benchmark.py`: Rolling-origin benchmark of Chronos-2 against naive, seasonal naive and ARIMA baselines.
- `results/`: Output of the rolling-origin benchmark.
- `explore_data.py`: Utility script for initial data exploration.
- `prediction_results.csv`: Final output comparing actual vs. predicted values.
- `actual_vs_predicted.png`: Correlation plot.
- `optimization_dashboard.png`: Full results dashboard.
- `histo_trafic.csv`: (Reference) Dataset of antenna traffic history.
- `DIM prédictif 2024 - Secteurs.xlsx`: (Reference) Metadata of antenna sectors.

## About Chronos-2
Chronos is a family of pretrained time series forecasting models that leverage language model architectures. A time series is transformed into a sequence of tokens via scaling and quantization, allowing the model to treat forecasting as a next-token prediction task.

For more information, visit the [Chronos GitHub repository](https://github.com/amazon-science/chronos-forecasting).
