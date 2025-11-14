Smart Func — symbolic-regression drawing demo

Short description
- This small project lets you draw freehand shapes (in `draw.py`) and attempt to recover symbolic formulas using PySR.
- It supports three strategies for model extraction:
  - explicit regression y = f(x) (`fit_explicit_curve`)
  - parametric regression x(t), y(t) (`fit_parametric_curve`)
  - implicit/algebraic regression F(x,y) = 0 (`fit_implicit_curve`) — useful for closed shapes like circles and ellipses

Files
- `draw.py`: interactive Matplotlib tool. Hold left mouse button and draw; releasing triggers resampling and symbolic regression. Results printed to console.
- `symbolic_regression_utils.py`: helper functions that call PySR with sensible defaults for explicit, parametric, and implicit regressions. Also includes simple curve-type detection and residual analysis.
- `IMPROVEMENTS.md`: notes and hints about the improvements and tuning parameters used in the project.
- `outputs/`: folder where past session outputs (hall_of_fame summaries, etc.) are stored.

Quick setup (PowerShell)
1. Create and activate a virtual environment (optional but recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install minimal dependencies:

```powershell
pip install pysr matplotlib scipy scikit-learn numpy
```

Notes: PySR has additional system requirements (a Julia binary). If PySR fails to install or run, see PySR installation docs: https://pysr.readthedocs.io/ for platform-specific steps.

Run the demo

```powershell
python draw.py
```
- A Matplotlib window opens. Draw with the left mouse button, then release.
- The console prints detected formulas, residual metrics, and suggested parametric/implicit forms.

What to look for in the code
- `draw.py`:
  - `FreehandDrawer.on_release()` — resamples points and selects the regression strategy.
  - `_fit_explicit_curve`, `_fit_closed_curve` — routines that call helpers in `symbolic_regression_utils.py`.
  - `_prepare_features` — prepares features for implicit regression.
- `symbolic_regression_utils.py`:
  - `fit_explicit_curve`, `fit_parametric_curve`, `fit_implicit_curve` — wrapper functions around PySR. See `variable_names` passed to `fit()` to get readable variable names in expressions.

Tuning tips (quick)
- Increase `niterations`, `population_size` in `symbolic_regression_utils.py` for better but slower fits.
- Prefer parametric regression for closed shapes (x(t), y(t)) — tends to find `cos(t)`/`sin(t)` forms for circles.
- For implicit regression, the helper currently builds a target based on radial deviation (distance minus mean radius) to give PySR a meaningful target.

License / credits
- None included. Add a license file if needed.
