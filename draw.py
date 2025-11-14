import numpy as np
from matplotlib import axes
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import splprep, splev
from pysr import PySRRegressor
from symbolic_regression_utils import (
    fit_implicit_curve,
    fit_explicit_curve,
    fit_parametric_curve,
    detect_curve_type,
    analyze_residuals,
)


class FreehandDrawer:
    def __init__(self, ax: axes.Axes, target_n=150, min_step=1e-3) -> None:
        self.ax = ax
        self.cid_press = ax.figure.canvas.mpl_connect(
            "button_press_event", self.on_press
        )
        self.cid_move = ax.figure.canvas.mpl_connect(
            "motion_notify_event", self.on_move
        )
        self.cid_release = ax.figure.canvas.mpl_connect(
            "button_release_event", self.on_release
        )

        self.drawing = False
        self.xs: list = []
        self.ys: list = []
        self.min_step = min_step
        self.target_n = target_n

        (self.raw_line,) = ax.plot(
            [], [], color="tab:blue", lw=2, alpha=0.8, label="raw"
        )
        (self.resampled_line,) = ax.plot(
            [], [], color="tab:orange", lw=2, alpha=0.9, label="resampled"
        )
        (self.fit_line,) = ax.plot(
            [], [], color="tab:green", lw=2, alpha=0.9, label="fit" 
        )

        ax.set_title("Hold LMB and draw. Release to get 150 equally spaced points.")
        ax.legend(loc="upper right")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)

    def on_press(self, event) -> None:
        if event.inaxes != self.ax or event.button != 1:
            return
        self.drawing = True
        self.xs = []
        self.ys = []
        self.raw_line.set_data([], [])
        self.resampled_line.set_data([], [])
        self.fit_line.set_data([], [])
        self.ax.figure.canvas.draw_idle()

    def on_move(self, event) -> None:
        if not self.drawing or event.inaxes != self.ax:
            return
        x, y = event.xdata, event.ydata

        if not self.xs:
            self.xs.append(x)
            self.ys.append(y)
        else:
            dx = x - self.xs[-1]
            dy = y - self.ys[-1]
            if (dx**2 + dy**2) ** 0.5 >= self.min_step:
                self.xs.append(x)
                self.ys.append(y)
        self.raw_line.set_data(self.xs, self.ys)
        self.ax.figure.canvas.draw_idle()

    def on_release(self, event) -> None:
        if event.button != 1:
            return
        self.drawing = False
        if len(self.xs) < 2:
            return
        xr, yr = np.array(self.xs), np.array(self.ys)
        xr_s, yr_s = resample_polyline_equal_arclen(xr, yr, self.target_n)
        self.resampled_line.set_data(xr_s, yr_s)
        self.ax.figure.canvas.draw_idle()

        print("\n" + "="*70)
        print("АНАЛІЗ НАДАНОЇ КРИВОЇ")
        print("="*70)
        
        curve_type = detect_curve_type(xr_s, yr_s)
        print(f"\n📊 Тип кривої: {curve_type}")
        
        if curve_type in ["symmetric_closed", "complex_closed"]:
            print("\n🔄 Детектовано ЗАМКНУТА КРИВА → використовуємо імпліцитну регресію")
            self._fit_closed_curve(xr_s, yr_s)
        else:
            print("\n📈 Детектовано ЗВИЧАЙНА КРИВА → використовуємо явну регресію")
            self._fit_explicit_curve(xr_s, yr_s)
    
    def _fit_explicit_curve(self, x, y):
        """Явна регресія y=f(x)"""
        try:
            print("\n" + "-"*70)
            print("1️⃣  ЯВНА РЕГРЕСІЯ: y = f(x)")
            print("-"*70)
            model = fit_explicit_curve(x, y, niterations=250, population_size=40)
            eq = model.sympy()
            print(f"✓ Найдена формула:\n   {eq}")
            
            # Оцінюємо якість
            y_pred = model.predict(x.reshape(-1, 1))
            metrics = analyze_residuals(y, y_pred)
            print(f"\n📊 Метрики:")
            print(f"   R² = {metrics['r2']:.6f}")
            print(f"   RMSE = {metrics['rmse']:.6f}")
            print(f"   MAE = {metrics['mae']:.6f}")

            # draw fit line using resample line
            x_fit = np.linspace(x.min(), x.max(), 300)
            y_fit = model.predict(x_fit.reshape(-1, 1))
            self.fit_line.set_data(x_fit, y_fit)
            self.ax.figure.canvas.draw_idle()

        except Exception as e:
            print(f"❌ Помилка: {e}")
    
    def _fit_closed_curve(self, x, y):
        """Параметрична та імпліцитна регресія для замкнутих кривих"""
        try:
            print("\n" + "-"*70)
            print("2️⃣  ПАРАМЕТРИЧНА РЕГРЕСІЯ: x(t), y(t)")
            print("-"*70)
            model_x, model_y, t = fit_parametric_curve(x, y, niterations=250)
            print(f"✓ Параметричні формули:")
            print(f"   x(t) = {model_x.sympy()}")
            print(f"   y(t) = {model_y.sympy()}")
        except Exception as e:
            print(f"❌ Помилка параметричної регресії: {e}")
        
        # Також спробуємо знайти алгебраїчне рівняння
        try:
            print("\n" + "-"*70)
            print("3️⃣  АЛГЕБРАЇЧНА РЕГРЕСІЯ: F(x,y)=0")
            print("-"*70)
            model = fit_implicit_curve(x, y, niterations=250, population_size=40)
            eq = model.sympy()
            print(f"✓ Алгебраїчна формула (F(x,y)=0):\n   {eq} = 0")
            
            # Оцінюємо якість
            features = self._prepare_features(x, y)
            residuals = model.predict(features)
            print(f"\n📊 Якість підгонки:")
            print(f"   Середнє |F(x,y)| = {np.mean(np.abs(residuals)):.6f}")
            print(f"   Max |F(x,y)| = {np.max(np.abs(residuals)):.6f}")
        except Exception as e:
            print(f"❌ Помилка алгебраїчної регресії: {e}")
    
    @staticmethod
    def _prepare_features(x, y):
        """Підготовка ознак для імпліцитної регресії"""
        # Нормалізація
        x_norm = (x - x.mean()) / (x.std() + 1e-8)
        y_norm = (y - y.mean()) / (y.std() + 1e-8)
        
        # Інженерні ознаки (тільки x та y, без поліномів)
        features = np.column_stack([
            x_norm,
            y_norm,
        ])
        return features



def resample_polyline_equal_arclen(x, y, n_points=150, smooth=0.1) -> tuple:
    """Resamples a polyline to have points equally spaced by arc length."""
    
    dx = np.diff(x)
    dy = np.diff(y)
    seg = np.hypot(dx, dy)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] == 0:
        return np.array([x[0]]*n_points), np.array([y[0]]*n_points)

    s_new = np.linspace(0, s[-1], n_points)

    x_new = np.interp(s_new, s, x)
    y_new = np.interp(s_new, s, y)

    return x_new, y_new


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(6, 6))
    drawer = FreehandDrawer(ax, target_n=150, min_step=1e-3)
    plt.show()
