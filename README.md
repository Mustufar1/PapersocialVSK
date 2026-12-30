# Dynamics and Stability of a Socio-Economic Conflict Model with Time Delays

This repository contains Python scripts accompanying the paper **“Dynamics and Stability of a Socio-Economic Conflict Model with Time Delays”** by Carlos H. Alliera and Andrés Rivera.

The scripts support the numerical analysis reported in the manuscript. They are provided to facilitate inspection and reproduction of the computations; they do not constitute an empirical calibration of the socio-economic model.

## Contents

- `scripts/crossing_curves.py`: computes equilibria and stability information for the parameter set used in the paper, constructs stability-switching curves in the two-delay parameter plane, performs numerical consistency checks, and generates `switching_curves.png` and `parametric_curves.txt`.
- `scripts/replicate_table5.py`: reproduces the numerical calculations for Table 5 at the default delay pairs, including the argument-principle root count and simulations of the delay differential system.

## Requirements

Python 3.10 or later is recommended. The following versions were available in the environment used to check the scripts’ syntax. They should not be interpreted as a record of the exact versions used to produce the results in the paper:

```bash
python -m pip install -r requirements.txt
```

## Running the scripts

From the repository root, run:

```bash
python scripts/crossing_curves.py
```

This script writes `switching_curves.png` and `parametric_curves.txt` to the current working directory. It also displays the generated figure.

To run the Table 5 calculations with the default delay pairs:

```bash
python scripts/replicate_table5.py
```

Specific delay pairs can be supplied as command-line arguments, with each pair written as `tau0,tau1`:

```bash
python scripts/replicate_table5.py 1,1 0.5,3.3 4,5
```

The simulation uses a time step of 0.01. In this script, both delays must be integer multiples of 0.01.

## Reproducibility notes

- The parameter values are those reported in the manuscript (Table 3, where applicable).
- The simulation in `replicate_table5.py` uses a constant initial history obtained by perturbing the coexistence equilibrium by up to 3%. The random generator uses the fixed seed `1`.
- The characteristic-root count is computed numerically using the argument principle and the polynomial coefficients specified in the script.
- The scripts retain the numerical tolerances, discretizations, and parameter values used for the reported computations. Numerical results may vary slightly with software versions and numerical-library implementations.

## Citation

If you use this code, please cite the accompanying paper. A version-specific DOI will be added here after the repository is archived in Zenodo.

## License

The code is distributed under the MIT License. See `LICENSE`.

