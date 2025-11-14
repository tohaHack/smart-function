"""
Utils for symbolic regression with support for closed curves
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from pysr import PySRRegressor


def fit_implicit_curve(x, y, niterations=300, population_size=50):
    """
    Finds an implicit formula F(x,y)=0 for closed curves
    This is better for circles, ellipses, etc.
    Strategy: instead of trying to predict 0, we create a synthetic target
    that represents the distance from the curve origin (should be ~0)
    """
    # Normalize
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_norm = scaler_x.fit_transform(x.reshape(-1, 1)).ravel()
    y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()
    
    # Feature engineering - include polynomial terms (only x and y, not x0, x1, etc)
    features = np.column_stack([
        x_norm,
        y_norm,
    ])
    
    # Target: a formula that evaluates to ~0 on the curve
    # Use residuals from fitting a circle/ellipse as synthetic target
    # This gives PySR something meaningful to optimize
    center_x, center_y = x_norm.mean(), y_norm.mean()
    distances = np.sqrt((x_norm - center_x)**2 + (y_norm - center_y)**2)
    mean_dist = distances.mean()
    
    # Target: deviation from mean radius (should be 0 for perfect circle)
    target = distances - mean_dist
    
    model = PySRRegressor(
        niterations=niterations,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "abs"],
        populations=25,
        population_size=population_size,
        complexity_of_constants=2,
        verbosity=0,
    )
    
    model.fit(features, target, variable_names=["x", "y"])
    return model


def fit_explicit_curve(x, y, niterations=250, population_size=40):
    """
    Finds an explicit formula y=f(x)
    Better for monotonic functions
    """
    x_data = x.reshape(-1, 1)
    
    model = PySRRegressor(
        niterations=niterations,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "exp", "log", "sin", "cos", "abs", "square"],
        populations=20,
        population_size=population_size,
        complexity_of_constants=2,
        verbosity=0,
    )
    
    model.fit(x_data, y, variable_names=["x"])
    return model


def fit_parametric_curve(x, y, niterations=300):
    """
    Finds parametric equations x(t), y(t) for closed curves
    """
    t = np.linspace(0, 1, len(x))
    
    # Регресія для x(t)
    model_x = PySRRegressor(
        niterations=niterations,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sin", "cos", "sqrt", "abs"],
        populations=15,
        population_size=30,
        verbosity=0,
    )
    model_x.fit(t.reshape(-1, 1), x, variable_names=["t"])
    
    # Регресія для y(t)
    model_y = PySRRegressor(
        niterations=niterations,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sin", "cos", "sqrt", "abs"],
        populations=15,
        population_size=30,
        verbosity=0,
    )
    model_y.fit(t.reshape(-1, 1), y, variable_names=["t"])
    
    return model_x, model_y, t


def detect_curve_type(x, y):
    """
    Finds the curve type to choose the best method
    """
    # check if closed
    dist_start_end = np.sqrt((x[0]-x[-1])**2 + (y[0]-y[-1])**2)
    mean_radius = np.sqrt(x.std()**2 + y.std()**2)
    is_closed = dist_start_end < 0.1 * mean_radius
    
    # Check for symmetry
    center_x, center_y = x.mean(), y.mean()
    distances = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    is_symmetric = distances.std() / distances.mean() < 0.15
    
    if is_closed and is_symmetric:
        return "symmetric_closed"
    elif is_closed:
        return "complex_closed"
    elif x.min() == x.max():
        return "vertical"
    else:
        return "explicit"


def analyze_residuals(y_true, y_pred):
    """
    Analyzes the quality of the fit
    """

    mse = np.mean((y_true - y_pred)**2)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(mse)
    r2 = 1 - (np.sum((y_true - y_pred)**2) / np.sum((y_true - y_true.mean())**2))
    
    return {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }
