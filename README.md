# Multivariable Linear Regression

This program runs a **multivariable linear regression algorithm** on two sets of student grade data to predict their final exam grades. It uses assignment grades, reading quiz grades, and midterm grades to make its predictions.

## How to Run

Run the following command in the terminal:

```bash
python3 main.py --both
```

## Output

The output displays which variables were used in the prediction and evaluates the model's performance using three metrics:

- **MAE (Mean Absolute Error):** Measures the average prediction error.
- **RMSE (Root Mean Squared Error):** Measures the average prediction error while penalizing larger errors.
- **R² (R-squared):** Measures how well the model explains the variation in final exam grades.