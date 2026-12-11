"""Least-squares linear regression using batch gradient descent, from scratch."""
import numpy as np

class LinearRegressionGD:
    def __init__(self, learning_rate=0.05, max_iterations=30000, tolerance=1e-8):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def fit(self, X, y):
        # Convert numbers to NumPy arrays containing decimals
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.shape != (len(X),) or len(X) < 2: # Make sure there isn't errors
            raise ValueError('Provide a feature matrix and matching target vector.')
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('Training values must be finite.')
        if self.learning_rate <= 0 or self.max_iterations < 1:
            raise ValueError('Learning rate and iteration limit must be positive.')
        
        # Standardize the input data 
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        Z = np.column_stack([np.ones(len(X)), (X-self.mean_)/self.scale_])

        # Initialize the coefficients at zero (they'll be updated)
        self.weights_ = np.zeros(Z.shape[1])
        self.loss_history_ = []
        self.converged_ = False

        for iteration in range(self.max_iterations):
            error = Z @ self.weights_ - y # Calculating the prediction errors
            loss = float(np.mean(error**2)) # Calculate MSE
            gradient = (2/len(y)) * (Z.T @ error)  # Adjust coefficients

            if not np.isfinite(loss):
                raise ValueError('Gradient descent diverged; reduce learning rate.')
            
            self.loss_history_.append(loss)

            if np.max(np.abs(gradient)) < self.tolerance:  # Checking for convergence
                self.converged_ = True
                break

            self.weights_ -= self.learning_rate * gradient # Update coefficients

        self.iterations_ = iteration + 1

        # Convert back to original units for a readable equation
        self.coef_ = self.weights_[1:] / self.scale_
        self.intercept_ = float(self.weights_[0] - self.mean_ @ self.coef_)
        return self # Return trained model

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.coef_) or not np.isfinite(X).all():
            raise ValueError('Prediction inputs must match the fitted feature count.')
        return self.intercept_ + X @ self.coef_ # Predict using the calculated coefficients

def regression_metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    error = predicted-actual
    total = np.sum((actual-actual.mean())**2)
    return {'MAE':float(np.mean(np.abs(error))), # Calculates average absolute difference between predicted and actual final grades
            'RMSE':float(np.sqrt(np.mean(error**2))), # Square root of the same thing as above that punishes larger prediction errors
            'R2':float(1-np.sum(error**2)/total) if total else None} # Calculate how well the model predicts compared to average

def leave_one_out(X, y):
    """Each student is predicted by a model fitted on all OTHER students."""
    predictions, baseline, diagnostics = [], [], []

    for held_out in range(len(y)):
        mask = np.arange(len(y)) != held_out # Loop through and create a mask to keep one student out
        model = LinearRegressionGD().fit(X[mask], y[mask]) # Create and train new model on remaining students

        predictions.append(float(model.predict(X[[held_out]])[0])) # Predict left out student
        baseline.append(float(y[mask].mean())) # Calculate final exam grade average for the rest of students

        diagnostics.append({
            'held_out_student': held_out + 1,
            'training_rows': int(mask.sum()),
            'iterations': model.iterations_,
            'converged': model.converged_
        })

    return np.array(predictions), np.array(baseline), diagnostics


'''
class RidgeRegression:
    """Ridge regression with standardized features and an unpenalized intercept."""

    def __init__(self, alpha=1.0):
        if alpha < 0:
            raise ValueError('Alpha must be nonnegative.')
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2 or y.shape != (len(X),) or len(X) < 2:
            raise ValueError('Provide a feature matrix and matching target vector.')
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('Training values must be finite.')

        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0

        Z_features = (X - self.mean_) / self.scale_
        Z = np.column_stack([np.ones(len(X)), Z_features])

        # Do not penalize the intercept.
        penalty = np.eye(Z.shape[1]) * self.alpha
        penalty[0, 0] = 0.0

        self.weights_ = np.linalg.solve(
            Z.T @ Z + penalty,
            Z.T @ y
        )

        self.coef_ = self.weights_[1:] / self.scale_
        self.intercept_ = float(
            self.weights_[0] - self.mean_ @ self.coef_
        )

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != len(self.coef_):
            raise ValueError('Prediction inputs must match the fitted feature count.')
        if not np.isfinite(X).all():
            raise ValueError('Prediction inputs must be finite.')

        return self.intercept_ + X @ self.coef_


def leave_one_out_ridge(X, y, alpha=1.0):
    """Evaluate Ridge regression using leave-one-out cross-validation."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    predictions = []
    baseline = []
    diagnostics = []

    for held_out in range(len(y)):
        mask = np.arange(len(y)) != held_out

        X_train = X[mask]
        y_train = y[mask]

        model = RidgeRegression(alpha=alpha).fit(X_train, y_train)

        predictions.append(float(model.predict(X[[held_out]])[0]))
        baseline.append(float(y_train.mean()))

        diagnostics.append({
            'held_out_student': held_out + 1,
            'training_rows': int(mask.sum()),
            'alpha': alpha
        })

    return np.array(predictions), np.array(baseline), diagnostics
'''