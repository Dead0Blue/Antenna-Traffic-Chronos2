Rolling-origin evaluation: 52 weekly origins (2023-01-02 to 2023-12-25), 86 sectors, expanding window, no look-ahead.

|   horizon | model          |    n |   RMSE |   MAE |   MASE |   RMSE_vs_naive |
|----------:|:---------------|-----:|-------:|------:|-------:|----------------:|
|         1 | chronos2       | 4446 |  6.935 | 3.819 |  1.546 |           0.902 |
|         1 | arima          | 4446 |  6.988 | 3.801 |  1.532 |           0.909 |
|         1 | naive          | 4446 |  7.688 | 4.085 |  1.627 |           1     |
|         1 | seasonal_naive | 4446 | 13.915 | 9.081 |  3.846 |           1.81  |
|         4 | chronos2       | 4188 |  8.692 | 5.029 |  2.094 |           0.868 |
|         4 | arima          | 4188 |  8.964 | 5.138 |  2.139 |           0.895 |
|         4 | naive          | 4188 | 10.016 | 5.703 |  2.314 |           1     |
|         4 | seasonal_naive | 4188 | 13.821 | 9.023 |  3.846 |           1.38  |

Diebold-Mariano tests (squared error, negative = chronos2 better):

|   horizon | model    | vs             |   mean_loss_diff |   DM_stat |   p_value |
|----------:|:---------|:---------------|-----------------:|----------:|----------:|
|         1 | chronos2 | naive          |         -10.9881 |   -3.01   |    0.0041 |
|         1 | chronos2 | seasonal_naive |        -145.537  |  -19.6356 |    0      |
|         1 | chronos2 | arima          |          -0.7236 |   -0.5324 |    0.5967 |
|         4 | chronos2 | naive          |         -24.7497 |   -3.8508 |    0.0003 |
|         4 | chronos2 | seasonal_naive |        -115.43   |  -12.9606 |    0      |
|         4 | chronos2 | arima          |          -4.8049 |   -1.2787 |    0.2072 |
