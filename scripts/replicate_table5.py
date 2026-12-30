"""
Replicates Table 5 (and the candidate points with tau0 < tau1).

  1) N(tau0,tau1): number of roots with Re>0 of p + q e^{-tau0 s} + r e^{-tau1 s},
     by the argument principle (polynomials p,q,r of Section 6.2).
  2) Simulation of system (1) with RK4 (step 0.01), constant history equal to
     E3 perturbed by up to +-3 % (random, fixed seed).
  3) Range of P2 and period over the last 300 time units; if the solution
     converges to E3, the period is estimated on the transient.

Usage:  python3 replicate_table5.py                  (default points)
        python3 replicate_table5.py 1,1 0.5,3.3 4,5  (pairs tau0,tau1)
Requires only numpy.  The delays must be multiples of 0.01.
"""
import sys
import math
import numpy as np

# ------------------------------------------------------------------ parameters (Table 3)
r1, r2 = 0.45, 0.5
K1, K2 = 20.0, 35.0
b1, b2 = 9.973e-3, 2.596e-2
m1, m2 = 0.002, 0.005
g1, g2 = 0.939, 1.563
al, ph, ps, ka = 0.06197, 0.0133, 5.053e-4, 0.1302
eta, a, eps = 0.03898, 0.1, 0.01


def h(E):
    return E / (eta + a * E)


def H(P1, P2):
    return 0.5 * (P1 + P2 - math.sqrt((P1 - P2) ** 2 + eps * eps) + 2 * eps)


def rhs(P1, P2, E, Ed0, Ed1):
    """System (1); Ed0 = E(t - tau0), Ed1 = E(t - tau1)."""
    return np.array([
        P1 * r1 * (1 - P1 / K1) - b1 * P1 * P2 + g1 * P1 * h(Ed0) - m1 * P1 * P1,
        P2 * r2 * (1 - P2 / K2) - b2 * P1 * P2 + g2 * P2 * h(Ed1) - m2 * P2 * P2,
        al * (1 - E) + ph * H(P1, P2) * (1 - E) - ps * P1 * P2 * E - ka * E,
    ])


# ------------------------------------------------------------------ equilibrium E3 (Newton)
def equilibrium_E3(x0=(48.283, 173.752, 0.139)):
    x = np.array(x0, dtype=float)
    f = lambda v: rhs(v[0], v[1], v[2], v[2], v[2])
    for _ in range(50):
        fx = f(x)
        J = np.zeros((3, 3))
        for j in range(3):
            d = np.zeros(3)
            d[j] = 1e-6 * max(1.0, abs(x[j]))
            J[:, j] = (f(x + d) - fx) / d[j]
        x = x - np.linalg.solve(J, fx)
    return x


E3 = equilibrium_E3()


# ------------------------------------------------------------------ N(tau0, tau1)
def p(l): return -(l ** 3 + 9.60749 * l ** 2 + 24.7951 * l + 9.09177)
def q(l): return -0.463822 * l + 8.10714
def r(l): return -12.8301 * l - 13.8395


def N(t0, t1, R=60.0, n=120001):
    """Roots with Re>0.  Contour: imaginary axis + large semicircle.
    p is cubic, so the arc contributes 3*pi; the axis contributes -2*(change of arg on [0,R])."""
    w = np.linspace(0.0, R, n)
    lam = 1j * w
    C = p(lam) + q(lam) * np.exp(-t0 * lam) + r(lam) * np.exp(-t1 * lam)
    d = np.unwrap(np.angle(C))
    return int(round((3 * math.pi - 2 * (d[-1] - d[0])) / (2 * math.pi)))


# ------------------------------------------------------------------ simulation
def simulate(t0, t1, T=1500.0, dt=0.01, pert=0.03, seed=1):
    k0, k1 = int(round(t0 / dt)), int(round(t1 / dt))
    kmax = max(k0, k1, 1)
    n = int(T / dt)
    rng = np.random.default_rng(seed)
    X = np.zeros((n + kmax + 1, 3))
    X[: kmax + 1] = E3 * (1 + pert * (2 * rng.random(3) - 1))   # constant history
    for j in range(kmax, kmax + n):
        s = X[j]
        e0a, e0b = X[j - k0, 2], X[j - k0 + 1, 2]   # E(t-tau0) at t and at t+dt
        e1a, e1b = X[j - k1, 2], X[j - k1 + 1, 2]
        e0m, e1m = 0.5 * (e0a + e0b), 0.5 * (e1a + e1b)   # linear interpolation (half step)
        k_1 = rhs(*s, e0a, e1a)
        k_2 = rhs(*(s + dt / 2 * k_1), e0m, e1m)
        k_3 = rhs(*(s + dt / 2 * k_2), e0m, e1m)
        k_4 = rhs(*(s + dt * k_3), e0b, e1b)
        X[j + 1] = s + dt / 6 * (k_1 + 2 * k_2 + 2 * k_3 + k_4)
    return X[kmax:]


def period_crossings(y, dt):
    """Period from the upward crossings of the mean."""
    m = y.mean()
    idx = np.where((y[:-1] < m) & (y[1:] >= m))[0]
    return np.diff(idx).mean() * dt if len(idx) > 2 else float("nan")


def period_transient(y, dt, threshold=1e-3):
    """Period of a damped oscillation: mean distance between local maxima
    of P2 - P2* (only maxima with deviation > threshold)."""
    dev = y - E3[1]
    pk = [i for i in range(1, len(dev) - 1)
          if dev[i] > dev[i - 1] and dev[i] >= dev[i + 1] and dev[i] > threshold]
    return np.diff(pk[:6]).mean() * dt if len(pk) >= 3 else float("nan")


def analyze(t0, t1, dt=0.01):
    X = simulate(t0, t1, dt=dt)
    tail = X[-int(300 / dt):, 1]
    lo, hi = tail.min(), tail.max()
    dist = np.abs(X[-1] - E3).max()
    if dist < 1e-6:                      # converges to E3
        behaviour = "converges to E3"
        rng_p2 = "-"
        per = period_transient(X[: int(400 / dt), 1], dt)
    else:
        behaviour = "sustained oscillation"
        rng_p2 = "[%.0f, %.0f]" % (lo, hi)
        per = period_crossings(tail, dt)
    return N(t0, t1), behaviour, rng_p2, per


if __name__ == "__main__":
    print("E3 =", np.round(E3, 4))
    pairs = [tuple(map(float, s.split(","))) for s in sys.argv[1:]] or [
        (1, 1), (0.5, 3.3), (4, 5), (0.5, 4.5), (2, 6), (3, 7), (4, 8)]
    print("%-10s %2s  %-22s %-12s %s" % ("(t0,t1)", "N", "behaviour", "range P2", "period"))
    for t0, t1 in pairs:
        n_, behaviour, rng_p2, per = analyze(t0, t1)
        print("%-10s %2d  %-22s %-12s %s" %
              ("(%g,%g)" % (t0, t1), n_, behaviour, rng_p2,
               "-" if math.isnan(per) else "%.1f" % per))