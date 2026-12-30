"""
Varsavsky system with two delays: equilibria, stability and switching (crossing) curves

    P1' = r1 P1 (1-P1/K1) - β1 P1 P2 + γ1 P1 h(E(t-τ0)) - μ1 P1²
    P2' = r2 P2 (1-P2/K2) - β2 P1 P2 + γ2 P2 h(E(t-τ1)) - μ2 P2²
    E'  = α(1-E) + φ H(P1,P2)(1-E) - ψ P1 P2 E - κ E

    h(E) = E/(η + a E),   H = smoothed minimum (with the shift +2ε)

At an equilibrium (P1*, P2*, E*) the characteristic equation is

    F(λ) = det(λI - J0 - Jτ0 e^{-λτ0} - Jτ1 e^{-λτ1})
         = P(λ) + Q(λ) e^{-λτ0} + R(λ) e^{-λτ1} = 0,    J0 = J - Jτ0 - Jτ1

(J = full Jacobian = the one at τ0 = τ1 = 0).

Contents:
  1. Equilibria: trivial, P1 only, P2 only and interior (scalar reduction in E).
  2. Stability at τ=0: eigenvalues of J and Routh–Hurwitz.
  3. Crossing curves in (τ0, τ1) with crossing direction (g0, g1).
  4. Count of roots with Re λ > 0 by the argument principle (map of regions).
  5. Independent validations (Jacobian, decomposition, determinant,
     crossing directions).
"""

import numpy as np
from scipy.optimize import brentq
from numpy.polynomial import Polynomial
import matplotlib.pyplot as plt

# ============================================================================
# 0. PARAMETERS
# ============================================================================

# Initial parameter set: has NO interior equilibrium
# (β1·β2 = 2.5e-3 exceeds (r1/K1+μ1)(r2/K2+μ2) = 4.7e-4).
PARAMS_INITIAL = {
    'r1': 0.45, 'K1': 20.0, 'r2': 0.5, 'K2': 35.0,
    'β1': 0.025, 'β2': 0.10,
    'μ1': 0.002, 'μ2': 0.005,
    'γ1': 0.2, 'γ2': 0.12,
    'α': 0.08, 'φ': 0.15, 'ψ': 0.06, 'κ': 0.06,
    'η': 0.02, 'a': 0.1, 'ε': 0.01
}

# Parameter set of Table 3 of the paper: it has a stable interior equilibrium
# at τ=0 and crossing curves.  It is an illustrative, non-calibrated example,
# not a modelling recommendation (P2* turns out to be much larger than K2).
PARAMS_PAPER = dict(PARAMS_INITIAL)
PARAMS_PAPER.update({
    'β1': 0.009973, 'β2': 0.02596,
    'γ1': 0.939, 'γ2': 1.563,
    'α': 0.06197, 'φ': 0.0133, 'ψ': 0.0005053, 'κ': 0.1302,
    'η': 0.03898
})

PARAMS = PARAMS_PAPER        # <-- change here to use your own parameters
TAU_MAX = 15.0               # delay range: [0, TAU_MAX]²
EQ_INDEX = 0                 # which interior equilibrium to analyze (if there are several)

# ============================================================================
# 1. BASIC FUNCTIONS
# ============================================================================

def h_holling(E, η, a):
    return E / (η + a * E)

def dh_holling(E, η, a):
    return η / (η + a * E)**2

def H_smooth(P1, P2, ε):
    """Smoothed minimum (model definition: includes +2ε)."""
    return 0.5 * (P1 + P2 - np.sqrt((P1 - P2)**2 + ε**2) + 2 * ε)

def dH_dP1(P1, P2, ε):
    d = P1 - P2
    return 0.5 * (1 - d / np.sqrt(d**2 + ε**2))

def dH_dP2(P1, P2, ε):
    d = P1 - P2
    return 0.5 * (1 + d / np.sqrt(d**2 + ε**2))

def rhs(x, p):
    """Vector field (at an equilibrium E(t-τ) = E)."""
    P1, P2, E = x
    h = h_holling(E, p['η'], p['a'])
    H = H_smooth(P1, P2, p['ε'])
    return np.array([
        p['r1'] * P1 * (1 - P1/p['K1']) - p['β1'] * P1 * P2 + p['γ1'] * P1 * h - p['μ1'] * P1**2,
        p['r2'] * P2 * (1 - P2/p['K2']) - p['β2'] * P1 * P2 + p['γ2'] * P2 * h - p['μ2'] * P2**2,
        p['α'] * (1 - E) + p['φ'] * H * (1 - E) - p['ψ'] * P1 * P2 * E - p['κ'] * E
    ])

def jacobian_full(x, p):
    """FULL Jacobian (equivalent to the one at τ0 = τ1 = 0)."""
    P1, P2, E = x
    h = h_holling(E, p['η'], p['a'])
    dh = dh_holling(E, p['η'], p['a'])
    H = H_smooth(P1, P2, p['ε'])
    dH1, dH2 = dH_dP1(P1, P2, p['ε']), dH_dP2(P1, P2, p['ε'])
    return np.array([
        [p['r1'] * (1 - 2*P1/p['K1']) - p['β1'] * P2 + p['γ1'] * h - 2 * p['μ1'] * P1,
         -p['β1'] * P1,
         p['γ1'] * P1 * dh],
        [-p['β2'] * P2,
         p['r2'] * (1 - 2*P2/p['K2']) - p['β2'] * P1 + p['γ2'] * h - 2 * p['μ2'] * P2,
         p['γ2'] * P2 * dh],
        [p['φ'] * dH1 * (1 - E) - p['ψ'] * P2 * E,
         p['φ'] * dH2 * (1 - E) - p['ψ'] * P1 * E,
         -p['α'] - p['φ'] * H - p['ψ'] * P1 * P2 - p['κ']]
    ])

def verify_jacobian(p, x=None, step=1e-6):
    """Compares the analytic Jacobian with centered finite differences."""
    x = np.array([10.0, 5.0, 0.3]) if x is None else np.asarray(x, float)
    Jn = np.column_stack([
        (rhs(x + step*np.eye(3)[j], p) - rhs(x - step*np.eye(3)[j], p)) / (2*step)
        for j in range(3)])
    J = jacobian_full(x, p)
    return np.max(np.abs(J - Jn)) / (1 + np.max(np.abs(Jn)))

# ============================================================================
# 2. EQUILIBRIA (scalar reduction in E)
# ============================================================================
# For P1, P2 > 0 the first two equations are linear in (P1, P2):
#     (r1/K1 + μ1) P1 + β1 P2 = r1 + γ1 h(E)
#     β2 P1 + (r2/K2 + μ2) P2 = r2 + γ2 h(E)
# and the third one becomes a scalar equation in E ∈ [0, 1].

def _a12(p):
    return p['r1']/p['K1'] + p['μ1'], p['r2']/p['K2'] + p['μ2']

def pop_from_E(E, p):
    a1, a2 = _a12(p)
    h = h_holling(E, p['η'], p['a'])
    M = np.array([[a1, p['β1']], [p['β2'], a2]])
    if abs(np.linalg.det(M)) < 1e-14:
        return None
    return np.linalg.solve(M, [p['r1'] + p['γ1'] * h, p['r2'] + p['γ2'] * h])

def scan_roots(f, n=2000):
    """Roots of f in [0,1] by sign change + Brent.
    (Does not detect tangential double roots.)"""
    Es = np.linspace(0.0, 1.0, n + 1)
    vals = np.array([f(E) for E in Es], dtype=float)
    roots = []
    for i in range(n):
        if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i] * vals[i+1] < 0:
            roots.append(brentq(f, Es[i], Es[i+1], xtol=1e-14, rtol=1e-14))
    return roots

def trivial_equilibrium(p):
    """P1=P2=0.  Note: H(0,0) = ε/2 because of the +2ε, so E0 ≠ α/(α+κ)."""
    c = p['α'] + p['φ'] * H_smooth(0.0, 0.0, p['ε'])
    return np.array([0.0, 0.0, c / (c + p['κ'])])

def p1_only_equilibria(p):
    a1, _ = _a12(p)
    P1_of = lambda E: (p['r1'] + p['γ1'] * h_holling(E, p['η'], p['a'])) / a1
    f = lambda E: (p['α'] * (1 - E) + p['φ'] * H_smooth(P1_of(E), 0.0, p['ε']) * (1 - E)
                   - p['κ'] * E)
    return [np.array([P1_of(E), 0.0, E]) for E in scan_roots(f)]

def p2_only_equilibria(p):
    _, a2 = _a12(p)
    P2_of = lambda E: (p['r2'] + p['γ2'] * h_holling(E, p['η'], p['a'])) / a2
    f = lambda E: (p['α'] * (1 - E) + p['φ'] * H_smooth(0.0, P2_of(E), p['ε']) * (1 - E)
                   - p['κ'] * E)
    return [np.array([0.0, P2_of(E), E]) for E in scan_roots(f)]

def interior_equilibria(p):
    def f(E):
        pp = pop_from_E(E, p)
        if pp is None:
            return np.nan
        P1, P2 = pp
        return (p['α'] * (1 - E) + p['φ'] * H_smooth(P1, P2, p['ε']) * (1 - E)
                - p['ψ'] * P1 * P2 * E - p['κ'] * E)
    out = []
    for E in scan_roots(f):
        pp = pop_from_E(E, p)
        if pp is not None and np.all(pp > 1e-8):
            out.append(np.array([pp[0], pp[1], E]))
    return out

def all_equilibria(p, tol=1e-8):
    """List of (type, equilibrium), checking the residual of the three equations."""
    cand = ([('trivial', trivial_equilibrium(p))]
            + [('P1-only', e) for e in p1_only_equilibria(p)]
            + [('P2-only', e) for e in p2_only_equilibria(p)]
            + [('interior', e) for e in interior_equilibria(p)])
    return [(t, e) for t, e in cand if np.linalg.norm(rhs(e, p)) < tol]

def coexistence_diagnostic(p):
    """Necessary condition for stable coexistence: (r1/K1+μ1)(r2/K2+μ2) > β1 β2."""
    a1, a2 = _a12(p)
    return a1 * a2, p['β1'] * p['β2']

# ============================================================================
# 3. DELAYED MATRICES AND POLYNOMIALS P, Q, R
# ============================================================================

def delay_matrices(eq, p):
    """J0 = J - Jτ0 - Jτ1: the derivatives with respect to E of γi Pi h(E(t-τi))
    belong to Jτ0 and Jτ1, NOT to J0."""
    P1, P2, E = eq
    dh = dh_holling(E, p['η'], p['a'])
    J = jacobian_full(eq, p)
    Jt0 = np.zeros((3, 3)); Jt0[0, 2] = p['γ1'] * P1 * dh
    Jt1 = np.zeros((3, 3)); Jt1[1, 2] = p['γ2'] * P2 * dh
    return J, J - Jt0 - Jt1, Jt0, Jt1

def get_characteristic_polynomials(eq, p):
    """
    P(λ) = det(λI - J0)                         = λ³ + b2 λ² + b1 λ + b0
    Q(λ) = det(λI - J0, row 1 → -Jτ0[0,:])       = a1 λ + a0   (exactly linear)
    R(λ) = det(λI - J0, row 2 → -Jτ1[1,:])       = c1 λ + c0   (exactly linear)
    """
    J, J0, Jt0, Jt1 = delay_matrices(eq, p)
    I3 = np.eye(3)

    def Q_of(lam):
        M = lam * I3 - J0
        M[0, :] = -Jt0[0, :]
        return np.linalg.det(M)

    def R_of(lam):
        M = lam * I3 - J0
        M[1, :] = -Jt1[1, :]
        return np.linalg.det(M)

    Q0, Q1, R0, R1 = Q_of(0.0), Q_of(1.0), R_of(0.0), R_of(1.0)
    return {'P_coeffs': np.real(np.poly(J0)),     # [1, b2, b1, b0]
            'Q_coeffs': [Q1 - Q0, Q0],            # [a1, a0]
            'R_coeffs': [R1 - R0, R0],            # [c1, c0]
            'J': J, 'J0': J0, 'Jtau0': Jt0, 'Jtau1': Jt1}

def PQR_at(lam, poly):
    b3, b2, b1, b0 = poly['P_coeffs']
    a1, a0 = poly['Q_coeffs']
    c1, c0 = poly['R_coeffs']
    return (b3*lam**3 + b2*lam**2 + b1*lam + b0, a1*lam + a0, c1*lam + c0)

# ============================================================================
# 4. STABILITY AT τ0 = τ1 = 0
# ============================================================================

def analyze_tau_zero(poly):
    """At τ=0: P+Q+R = λ³ + h2 λ² + h1 λ + h0 (Routh–Hurwitz)."""
    J = poly['J']
    _, b2, b1, b0 = poly['P_coeffs']
    a1, a0 = poly['Q_coeffs']
    c1, c0 = poly['R_coeffs']
    h2, h1, h0 = b2, b1 + a1 + c1, b0 + a0 + c0
    ev = np.linalg.eigvals(J)
    return {
        'evals': ev,
        'n_unstable': int(np.sum(ev.real > 0)),
        'stable': bool(np.all(ev.real < 0)),
        'routh_hurwitz': bool(h2 > 0 and h1 > 0 and h0 > 0 and h2 * h1 > h0),
        'h': (h2, h1, h0),
        'consistent': bool(np.allclose(np.poly(J), [1, h2, h1, h0], rtol=1e-6, atol=1e-8)),
        'PQR0': h0,                       # ≈ 0 ⇒ root at λ = 0
    }

# ============================================================================
# 5. CROSSING DIRECTION
# ============================================================================

def crossing_gradient(ω, τ0, τ1, poly):
    """
    Re(dλ) = g0 dτ0 + g1 dτ1  at a root λ = iω, with
        g0 = Re(λ Q e0 / F_λ),   g1 = Re(λ R e1 / F_λ),
        F_λ = P' + Q' e0 + R' e1 - τ0 Q e0 - τ1 R e1.
    g is normal to the curve and points towards Re λ > 0 (N increases by 2).
    """
    b3, b2, b1, b0 = poly['P_coeffs']
    a1, _ = poly['Q_coeffs']
    c1, _ = poly['R_coeffs']
    lam = 1j * ω
    _, Qv, Rv = PQR_at(lam, poly)
    e0, e1 = np.exp(-lam * τ0), np.exp(-lam * τ1)
    Fl = (3*b3*lam**2 + 2*b2*lam + b1) + a1*e0 + c1*e1 - τ0*Qv*e0 - τ1*Rv*e1
    if abs(Fl) < 1e-12:
        return np.nan, np.nan
    return (lam * Qv * e0 / Fl).real, (lam * Rv * e1 / Fl).real

# ============================================================================
# 6. CROSSING CURVES
# ============================================================================

def omega_upper_bound(poly):
    """Cauchy bound: every root of F with Re λ ≥ 0 satisfies |λ| < ρ."""
    _, b2, b1, b0 = poly['P_coeffs']
    a1, a0 = poly['Q_coeffs']
    c1, c0 = poly['R_coeffs']
    return 1.0 + max(abs(b2), abs(b1) + abs(a1) + abs(c1), abs(b0) + abs(a0) + abs(c0))

def find_switching_curves(poly, n_omega=800, tau_max=TAU_MAX):
    """
    For each ω:  |P + Q e^{-iωτ0}|² = |R|²  ⇒  Φ0 + Φ1 cos(ωτ0) + Φ2 sin(ωτ0) = 0.
    Returns rows [τ0, τ1, ω, g0, g1, sign] and the diagnostic per ω.
    """
    # Coarse (vectorized) pass to locate where there is a solution (ratio ≤ 1);
    # then the sweep is refined only on [1e-3, ω_hi] to obtain continuous curves.
    ρ = omega_upper_bound(poly)
    ω_c = np.linspace(1e-3, ρ, 40000)
    Pc, Qc, Rc = PQR_at(1j * ω_c, poly)
    Wc = Pc * np.conj(Qc)
    Sc = np.hypot(2 * Wc.real, -2 * Wc.imag)
    Φ0c = np.abs(Pc)**2 + np.abs(Qc)**2 - np.abs(Rc)**2
    ok_c = (Sc > 1e-14) & (np.abs(Rc)**2 > 1e-14) & (np.abs(Φ0c) <= Sc)
    if not ok_c.any():
        return np.empty((0, 6)), np.empty((0, 5))
    ω_hi = min(ρ, ω_c[ok_c].max() * 1.02)
    omegas = np.linspace(1e-3, ω_hi, n_omega)
    rows, diag = [], []
    for ω in omegas:
        lam = 1j * ω
        Pv, Qv, Rv = PQR_at(lam, poly)
        R2 = abs(Rv)**2
        Φ0 = abs(Pv)**2 + abs(Qv)**2 - R2
        W = Pv * np.conj(Qv)
        Φ1, Φ2 = 2 * W.real, -2 * W.imag
        S = np.hypot(Φ1, Φ2)
        if S < 1e-14 or R2 < 1e-14:
            diag.append([ω, R2, Φ0, S, np.inf]); continue
        ratio = abs(Φ0) / S
        diag.append([ω, R2, Φ0, S, ratio])
        if ratio > 1:
            continue
        Γ = np.arctan2(Φ2, Φ1)
        Υ = np.arccos(np.clip(-Φ0 / S, -1, 1))
        for sgn in (+1, -1):
            θ0 = (Γ + sgn * Υ) % (2 * np.pi)
            k = 0
            while (θ0 + 2*np.pi*k) / ω <= tau_max:
                τ0 = (θ0 + 2*np.pi*k) / ω
                z = -(Pv + Qv * np.exp(-lam * τ0)) / Rv     # = e^{-iωτ1}
                θ1 = (-np.angle(z)) % (2 * np.pi)
                s = 0
                while (θ1 + 2*np.pi*s) / ω <= tau_max:
                    τ1 = (θ1 + 2*np.pi*s) / ω
                    g0, g1 = crossing_gradient(ω, τ0, τ1, poly)
                    rows.append([τ0, τ1, ω, g0, g1, sgn])
                    s += 1
                k += 1
    curves = np.array(rows) if rows else np.empty((0, 6))
    return curves, np.array(diag)

# ============================================================================
# 7. ROOT COUNT (argument principle)
# ============================================================================

def make_root_counter(poly, n_axis=None):
    """
    N(τ0, τ1) = # of roots of F with Re λ > 0, by the argument principle on
    the contour of the right half-plane (imaginary axis + semicircle |λ| = ρ).
    Returns (count, ρ); count(τ0, τ1) -> (N, deviation from the nearest integer).
    """
    ρ = omega_upper_bound(poly) * 1.5
    if n_axis is None:                          # resolution adapted to the size of ρ
        n_axis = int(min(max(4001, 700 * ρ), 300000))
    lam = 1j * np.linspace(ρ, -ρ, n_axis)       # from +iρ to -iρ
    Pv, Qv, Rv = PQR_at(lam, poly)

    def arc_change(τ0, τ1):                     # right arc, from -iρ to +iρ
        def w(l):
            Pp, Qp, Rp = PQR_at(l, poly)
            return (Pp + Qp*np.exp(-l*τ0) + Rp*np.exp(-l*τ1)) / l**3
        return 3*np.pi + np.angle(w(1j*ρ)) - np.angle(w(-1j*ρ))

    def count(τ0, τ1):
        F = Pv + Qv*np.exp(-lam*τ0) + Rv*np.exp(-lam*τ1)
        ph = np.unwrap(np.angle(F))
        N = (arc_change(τ0, τ1) + (ph[-1] - ph[0])) / (2*np.pi)
        return int(round(N)), abs(N - round(N))

    return count, ρ

# ============================================================================
# 8. INDEPENDENT VALIDATIONS
# ============================================================================

def verify_decomposition(poly, n_tests=8, seed=0):
    """det(λI - J0 - Jτ0 e0 - Jτ1 e1)  vs  P + Q e0 + R e1."""
    rng = np.random.default_rng(seed)
    J0, Jt0, Jt1 = poly['J0'], poly['Jtau0'], poly['Jtau1']
    worst = 0.0
    for _ in range(n_tests):
        lam = rng.normal() + 1j * rng.normal()
        τ0, τ1 = rng.uniform(0, 3, 2)
        e0, e1 = np.exp(-lam*τ0), np.exp(-lam*τ1)
        d = np.linalg.det(lam*np.eye(3) - J0 - Jt0*e0 - Jt1*e1)
        Pv, Qv, Rv = PQR_at(lam, poly)
        worst = max(worst, abs(d - (Pv + Qv*e0 + Rv*e1)) / (1 + abs(d)))
    return worst

def check_curve_points(curves, poly, n_max=1500, seed=1):
    """Relative residual of the ORIGINAL determinant at points (τ0, τ1, iω)."""
    if len(curves) == 0:
        return np.array([])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(curves), size=min(n_max, len(curves)), replace=False)
    J0, Jt0, Jt1 = poly['J0'], poly['Jtau0'], poly['Jtau1']
    res = []
    for τ0, τ1, ω in curves[idx, :3]:
        lam = 1j * ω
        M = lam*np.eye(3) - J0 - Jt0*np.exp(-lam*τ0) - Jt1*np.exp(-lam*τ1)
        Pv, Qv, Rv = PQR_at(lam, poly)
        res.append(abs(np.linalg.det(M)) / (abs(Pv) + abs(Qv) + abs(Rv)))
    return np.array(res)

def verify_directions(curves, counter, n_test=60, δ=1e-3, seed=2):
    """N(p + δĝ) - N(p - δĝ) must be +2 at random points of the curves."""
    rng = np.random.default_rng(seed)
    ok = bad = skipped = tested = 0
    for i in rng.permutation(len(curves)):
        if tested >= n_test:
            break
        τ0, τ1, ω, g0, g1, _ = curves[i]
        g = np.array([g0, g1])
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < 1e-12:
            skipped += 1; continue
        ĝ = g / np.linalg.norm(g)
        p_plus, p_minus = np.array([τ0, τ1]) + δ*ĝ, np.array([τ0, τ1]) - δ*ĝ
        if p_minus.min() < 0:
            skipped += 1; continue
        (Np, ep), (Nm, em) = counter(*p_plus), counter(*p_minus)
        tested += 1
        if Np - Nm == 2 and ep < 0.2 and em < 0.2:
            ok += 1
        else:
            bad += 1
    return ok, bad, skipped

# ============================================================================
# 9. PARAMETRIC EQUATIONS OF THE CROSSING CURVES
# ============================================================================
# At λ = iω:  P(iω) = (b0 - b2 ω²) + i (b1 ω - b3 ω³),  Q(iω) = a0 + i a1 ω,
#             R(iω) = c0 + i c1 ω.   Defining
#     Φ0 = |P|² + |Q|² - |R|²,   Φ1 = 2 Re(P Q̄),   Φ2 = -2 Im(P Q̄)
# (polynomials in ω), the curves where purely imaginary roots exist are
#     τ0^{σ,k}(ω) = [ θ0^σ(ω) + 2πk ] / ω ,   θ0^σ = (Γ + σΥ) mod 2π
#     τ1^{σ,s}(ω) = [ θ1^σ(ω) + 2πs ] / ω ,   θ1^σ = arg[ -R (P̄ + Q̄ e^{iθ0^σ}) ] mod 2π
#  with Γ = atan2(Φ2, Φ1),  Υ = arccos(-Φ0/√(Φ1²+Φ2²)),  σ = ±1,  k, s = 0, 1, 2, ...
#  and ω ∈ Ω = { ω > 0 : Δ(ω) = Φ1² + Φ2² - Φ0² ≥ 0 }.

_SUP = str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹')

def poly_str(P, var='ω'):
    """Polynomial (numpy Polynomial) as text, in ascending powers."""
    c = np.asarray(P.coef, float)
    tol = 1e-12 * max(1.0, np.max(np.abs(c)))
    out = ''
    for i, ci in enumerate(c):
        if abs(ci) < tol:
            continue
        mono = '' if i == 0 else (var if i == 1 else var + str(i).translate(_SUP))
        body = f'{abs(ci):.6g}' + ('' if mono == '' else ' ' + mono)
        out += (('-' if ci < 0 else '') + body) if out == '' else \
               ((' - ' if ci < 0 else ' + ') + body)
    return out or '0'

def phase_polynomials(poly):
    """Re/Im of P, Q, R at iω and the polynomials Φ0, Φ1, Φ2, Δ (all in ω)."""
    b3, b2, b1, b0 = poly['P_coeffs']
    a1, a0 = poly['Q_coeffs']
    c1, c0 = poly['R_coeffs']
    Pr, Pi = Polynomial([b0, 0, -b2]), Polynomial([0, b1, 0, -b3])
    Qr, Qi = Polynomial([a0]), Polynomial([0, a1])
    Rr, Ri = Polynomial([c0]), Polynomial([0, c1])
    Φ0 = Pr**2 + Pi**2 + Qr**2 + Qi**2 - Rr**2 - Ri**2
    Φ1 = 2 * (Pr*Qr + Pi*Qi)
    Φ2 = 2 * (Pr*Qi - Pi*Qr)
    return {'Pr': Pr, 'Pi': Pi, 'Qr': Qr, 'Qi': Qi, 'Rr': Rr, 'Ri': Ri,
            'Φ0': Φ0, 'Φ1': Φ1, 'Φ2': Φ2, 'Δ': Φ1**2 + Φ2**2 - Φ0**2}

def verify_phase_polynomials(poly, n_tests=6, seed=3):
    """Φ0, Φ1, Φ2 (polynomials) vs direct evaluation with P(iω), Q(iω), R(iω)."""
    ph = phase_polynomials(poly)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for ω in rng.uniform(0.05, 3.0, n_tests):
        Pv, Qv, Rv = PQR_at(1j * ω, poly)
        W = Pv * np.conj(Qv)
        ref = np.array([abs(Pv)**2 + abs(Qv)**2 - abs(Rv)**2, 2*W.real, -2*W.imag])
        val = np.array([ph['Φ0'](ω), ph['Φ1'](ω), ph['Φ2'](ω)])
        worst = max(worst, np.max(np.abs(val - ref)) / (1 + np.max(np.abs(ref))))
    return worst

def admissible_omega_intervals(poly):
    """
    Ω = {ω>0 : Δ(ω) ≥ 0}.  Δ is even in ω, so it is solved in u = ω²:
    the endpoints of Ω are the positive real roots of Δ.
    """
    Δ = phase_polynomials(poly)['Δ']
    c = Δ.coef
    if len(c) > 1 and np.max(np.abs(c[1::2])) > 1e-9 * np.max(np.abs(c)):
        raise ValueError("Δ(ω) should be even in ω")
    r = Polynomial(c[0::2]).roots()
    r = r[(np.abs(r.imag) < 1e-9 * np.maximum(1.0, np.abs(r.real))) & (r.real > 1e-14)].real
    edges = np.concatenate([[0.0], np.sort(np.sqrt(r)), [np.sqrt(r.max()) * 1.5 + 1.0 if len(r) else 1.0]])
    ints = []
    for a, b in zip(edges[:-1], edges[1:]):
        if Δ(0.5 * (a + b)) >= 0:
            if ints and abs(ints[-1][1] - a) < 1e-12:      # merge contiguous pieces
                ints[-1] = (ints[-1][0], b)
            else:
                ints.append((a, b))
    return ints

def theta_branches(ω, σ, poly, ph=None):
    """(θ0^σ(ω), θ1^σ(ω)) ∈ [0, 2π)²  (ω may be an array)."""
    ph = ph or phase_polynomials(poly)
    ω = np.asarray(ω, float)
    f0, f1, f2 = ph['Φ0'](ω), ph['Φ1'](ω), ph['Φ2'](ω)
    S = np.hypot(f1, f2)
    Γ = np.arctan2(f2, f1)
    Υ = np.arccos(np.clip(-f0 / S, -1, 1))
    θ0 = np.mod(Γ + σ * Υ, 2 * np.pi)
    Pv, Qv, Rv = PQR_at(1j * ω, poly)
    θ1 = np.mod(np.angle(-Rv * (np.conj(Pv) + np.conj(Qv) * np.exp(1j * θ0))), 2 * np.pi)
    return θ0, θ1

def parametric_branches(poly, tau_max=TAU_MAX, n=3000):
    """Branches (σ, k, s) with the points that fall in [0, tau_max]²."""
    ph = phase_polynomials(poly)
    branches = []
    for ωa, ωb in admissible_omega_intervals(poly):
        # Dense sampling near ω→0⁺ and near ωb (there θ varies like √(ωb-ω))
        ω = np.unique(np.concatenate([np.linspace(max(ωa, 1e-6), ωb, n),
                                      np.geomspace(max(ωa, 1e-4), ωb, n),
                                      ωb - (ωb - max(ωa, 1e-6)) * np.geomspace(1e-9, 1, n)]))
        kmax = int(np.ceil(tau_max * ωb / (2 * np.pi))) + 1
        for σ in (+1, -1):
            θ0, θ1 = theta_branches(ω, σ, poly, ph)
            for k in range(kmax + 1):
                τ0 = (θ0 + 2*np.pi*k) / ω
                for s in range(kmax + 1):
                    τ1 = (θ1 + 2*np.pi*s) / ω
                    m = (τ0 <= tau_max) & (τ1 <= tau_max)
                    if m.sum() >= 2:
                        branches.append({'σ': σ, 'k': k, 's': s,
                                         'ω': ω[m], 'τ0': τ0[m], 'τ1': τ1[m]})
    return branches

def turning_points(poly, tau_max=TAU_MAX):
    """Turning points: at the finite endpoints of Ω (Δ=0) the branches σ=+1 and σ=-1 meet."""
    ph = phase_polynomials(poly)
    pts = []
    for _, ωb in admissible_omega_intervals(poly):
        if ph['Δ'](ωb * 1.01) > 0:          # ωb is not a root of Δ (artificial bound)
            continue
        θ0, θ1 = theta_branches(ωb, +1, poly, ph)
        kmax = int(np.ceil(tau_max * ωb / (2 * np.pi))) + 1
        for k in range(kmax + 1):
            for s in range(kmax + 1):
                τ0, τ1 = (θ0 + 2*np.pi*k) / ωb, (θ1 + 2*np.pi*s) / ωb
                if τ0 <= tau_max and τ1 <= tau_max:
                    pts.append((ωb, k, s, float(τ0), float(τ1)))
    return pts

def verify_orientation(poly, n_test=400, seed=4, h=1e-6):
    """
    Orientation rule: when each curve is traversed with increasing ω, the side towards
    which g points (where N increases by 2) is the LEFT for σ=+1 and the RIGHT for σ=-1,
    that is, sign[t × g] = σ  with t = (dτ0/dω, dτ1/dω).
    Returns {σ: (matches, total)}.
    """
    rng = np.random.default_rng(seed)
    ph = phase_polynomials(poly)
    ints = admissible_omega_intervals(poly)
    res = {+1: [0, 0], -1: [0, 0]}
    wrap = lambda d: (d + np.pi) % (2 * np.pi) - np.pi
    for _ in range(n_test):
        ωa, ωb = ints[rng.integers(len(ints))]
        ω = rng.uniform(ωa + 0.05*(ωb - ωa), ωb - 0.05*(ωb - ωa))
        σ = int(rng.choice([+1, -1]))
        θ0, θ1 = theta_branches(ω, σ, poly, ph)
        θ0p, θ1p = theta_branches(ω + h, σ, poly, ph)
        θ0m, θ1m = theta_branches(ω - h, σ, poly, ph)
        dθ0, dθ1 = wrap(θ0p - θ0m) / (2*h), wrap(θ1p - θ1m) / (2*h)
        k, s = int(rng.integers(0, 3)), int(rng.integers(0, 3))
        τ0, τ1 = (θ0 + 2*np.pi*k) / ω, (θ1 + 2*np.pi*s) / ω
        t = np.array([(dθ0 - τ0) / ω, (dθ1 - τ1) / ω])      # dτ/dω
        g0, g1 = crossing_gradient(ω, τ0, τ1, poly)
        if not (np.isfinite(g0) and np.isfinite(g1)) or np.linalg.norm(t) < 1e-9:
            continue
        cross = t[0] * g1 - t[1] * g0
        res[σ][1] += 1
        res[σ][0] += int(np.sign(cross) == σ)
    return {σ: tuple(v) for σ, v in res.items()}

def parametric_report(poly, tau_max=TAU_MAX):
    """Text with the parametric equations of the curves where stability changes."""
    ph = phase_polynomials(poly)
    ints = admissible_omega_intervals(poly)
    u = Polynomial(ph['Δ'].coef[0::2])
    L = ["=" * 70,
         "PARAMETRIC EQUATIONS OF THE STABILITY-SWITCHING CURVES",
         "=" * 70,
         "Purely imaginary roots λ = iω of  F = P + Q e^{-λτ0} + R e^{-λτ1}:",
         "",
         "  Re P(iω) = " + poly_str(ph['Pr']),
         "  Im P(iω) = " + poly_str(ph['Pi']),
         "  Re Q(iω) = " + poly_str(ph['Qr']) + "      Im Q(iω) = " + poly_str(ph['Qi']),
         "  Re R(iω) = " + poly_str(ph['Rr']) + "      Im R(iω) = " + poly_str(ph['Ri']),
         "",
         "  Φ0(ω) = |P|² + |Q|² - |R|²        = " + poly_str(ph['Φ0']),
         "  Φ1(ω) = 2 Re(P Q̄)                 = " + poly_str(ph['Φ1']),
         "  Φ2(ω) = -2 Im(P Q̄)                = " + poly_str(ph['Φ2']),
         "",
         "Domain of ω:  Δ(ω) = Φ1² + Φ2² - Φ0² ≥ 0   (Δ is even; with u = ω²:)",
         "  Δ(u) = " + poly_str(u, var='u'),
         "  Ω = " + (" ∪ ".join(f"(0, {b:.6g}]" if a == 0 else f"[{a:.6g}, {b:.6g}]"
                              for a, b in ints) if ints else "∅"),
         "",
         "Curves  (σ = ±1;  k, s = 0, 1, 2, ...;  ω ∈ Ω):",
         "  τ0^{σ,k}(ω) = [ θ0^σ(ω) + 2πk ] / ω ,   θ0^σ(ω) = ( Γ(ω) + σ Υ(ω) ) mod 2π",
         "  τ1^{σ,s}(ω) = [ θ1^σ(ω) + 2πs ] / ω ,   θ1^σ(ω) = arg[ -R(iω)( conj(P(iω)) + conj(Q(iω)) e^{iθ0^σ} ) ] mod 2π",
         "  Γ(ω) = atan2(Φ2, Φ1),   Υ(ω) = arccos( -Φ0 / √(Φ1² + Φ2²) ) ∈ [0, π]",
         "",
         "Each point of these curves has a conjugate pair ±iω of roots on the imaginary",
         "axis. Crossing them in the direction of g increases N by 2 (instability).",
         "Orientation (numerically verified in every run): when the curve is traversed",
         "with increasing ω, the region with 2 more roots with Re λ > 0 lies on the LEFT",
         "for σ = +1 and on the RIGHT for σ = -1.",
         "Note: θ0, θ1 are taken in [0, 2π); where θ «wraps» (goes from 2π to 0) the same",
         "geometric curve changes index (k, s), so a label (σ,k,s) may group",
         "geometrically separate pieces.",
         "As ω → 0⁺ the curves escape to τ → ∞. The branches σ=+1 and σ=-1 meet at the",
         "finite endpoints of Ω (Δ=0), forming a single curve with a turning point.",
         ""]
    tips = turning_points(poly, tau_max)
    if tips:
        L.append(f"Turning points inside [0, {tau_max:g}]²  (ω, k, s → τ0, τ1):")
        for ωb, k, s, t0_, t1_ in tips:
            L.append(f"  ω = {ωb:.6g},  k = {k}, s = {s}  →  (τ0, τ1) = ({t0_:.5f}, {t1_:.5f})")
        L.append("")
    br = parametric_branches(poly, tau_max)
    L.append(f"Branches with points in [0, {tau_max:g}]²:")
    L.append("   σ   k   s    ω in the window          τ0 in the window         τ1 in the window")
    for b in sorted(br, key=lambda b: (-b['σ'], b['k'], b['s'])):
        L.append(f"  {b['σ']:+d}  {b['k']:2d}  {b['s']:2d}   "
                 f"[{b['ω'].min():8.5f}, {b['ω'].max():8.5f}]   "
                 f"[{b['τ0'].min():7.4f}, {b['τ0'].max():7.4f}]   "
                 f"[{b['τ1'].min():7.4f}, {b['τ1'].max():7.4f}]")
    return L

def _segments(b, jump=0.25):
    """Splits a branch into continuous pieces (θ mod 2π jumps when it wraps)."""
    τ0, τ1 = b['τ0'], b['τ1']
    cut = np.where(np.hypot(np.diff(τ0), np.diff(τ1)) > jump)[0] + 1
    return [(τ0[i:j], τ1[i:j]) for i, j in zip(np.r_[0, cut], np.r_[cut, len(τ0)]) if j - i >= 2]

# ============================================================================
# 10. MAIN
# ============================================================================

if __name__ == "__main__":
    p = PARAMS
    print("=" * 70)
    print("VARSAVSKY SYSTEM WITH TWO DELAYS")
    print("=" * 70)

    # --- Jacobian ---------------------------------------------------------------
    print(f"\nJacobian check (analytic vs finite differences): "
          f"{verify_jacobian(p):.2e}")

    # --- equilibria -------------------------------------------------------------
    lhs, rhs_ = coexistence_diagnostic(p)
    print(f"\nCoexistence condition: (r1/K1+μ1)(r2/K2+μ2) = {lhs:.3e}  vs  "
          f"β1β2 = {rhs_:.3e}  →  {'OK' if lhs > rhs_ else 'NOT satisfied'}")

    eqs = all_equilibria(p)
    print(f"\n=== EQUILIBRIA ({len(eqs)}) — eigenvalues of J (τ=0) ===")
    for tipo, e in eqs:
        ev = np.linalg.eigvals(jacobian_full(e, p))
        estado = 'stable' if np.all(ev.real < 0) else 'unstable'
        print(f"  {tipo:8s} P1={e[0]:10.5f}  P2={e[1]:10.5f}  E={e[2]:.5f}   "
              f"max Re λ = {ev.real.max():+.5f}  ({estado} at τ=0)")

    interiores = [e for t, e in eqs if t == 'interior']
    if not interiores:
        raise SystemExit("\n⚠ There is no interior equilibrium with these parameters: there is no "
                         "(τ0, τ1) plane to analyze.\n  Lower β1·β2 below "
                         "(r1/K1+μ1)(r2/K2+μ2) or use PARAMS_PAPER.")
    eq = interiores[min(EQ_INDEX, len(interiores) - 1)]
    print(f"\n→ Analyzing interior equilibrium: P1*={eq[0]:.5f}, P2*={eq[1]:.5f}, E*={eq[2]:.5f}")

    # --- polynomials and stability at τ=0 -----------------------------------------
    poly = get_characteristic_polynomials(eq, p)
    _, b2, b1, b0 = poly['P_coeffs']
    (a1, a0), (c1, c0) = poly['Q_coeffs'], poly['R_coeffs']
    print("\n=== CHARACTERISTIC POLYNOMIALS ===")
    print(f"P(λ) = λ³ + {b2:.6f} λ² + {b1:.6f} λ + {b0:.6f}")
    print(f"Q(λ) = {a1:.6f} λ + {a0:.6f}")
    print(f"R(λ) = {c1:.6f} λ + {c0:.6f}")

    t0 = analyze_tau_zero(poly)
    print("\n=== STABILITY AT τ0 = τ1 = 0 ===")
    for i, ev in enumerate(t0['evals']):
        print(f"  λ_{i+1} = {ev.real:+.6f} {ev.imag:+.6f}i")
    print(f"  Routh–Hurwitz: {'STABLE' if t0['routh_hurwitz'] else 'UNSTABLE'} | "
          f"eigenvalues: {'STABLE' if t0['stable'] else 'UNSTABLE'} | "
          f"P+Q+R equals det(λI-J): {t0['consistent']}")
    print(f"  P(0)+Q(0)+R(0) = {t0['PQR0']:.3e}  (≈0 ⇒ root at λ=0)")
    if not t0['stable']:
        print(f"  ⚠ Already unstable at τ=0 ({t0['n_unstable']} root(s) with Re>0): "
              "there is no stable region emanating from the origin.")

    print(f"\nCheck det vs P+Q e+R e: max relative error = {verify_decomposition(poly):.2e}")

    # --- curves ---------------------------------------------------------------------
    print("\nComputing crossing curves...")
    curves, diagnostics = find_switching_curves(poly)
    print(f"✓ ω with a solution (ratio ≤ 1): {int(np.sum(diagnostics[:, 4] <= 1))} of "
          f"{len(diagnostics)}   |   curve points: {len(curves)}")

    counter, ρ = make_root_counter(poly)
    N00 = counter(0.0, 0.0)[0]
    print(f"\n=== ARGUMENT-PRINCIPLE COUNT (ρ = {ρ:.3f}) ===")
    print(f"  N(0,0) = {N00}  vs  eigenvalues of J with Re>0 = {t0['n_unstable']}")

    if len(curves) == 0:
        raise SystemExit("\n⚠ No crossing curves in [0, TAU_MAX]²: the delays do not "
                         "destabilize in this range.")

    res = check_curve_points(curves, poly)
    print(f"  Residual |det|/(|P|+|Q|+|R|) at {len(res)} points: max = {res.max():.2e}")
    ok, bad, skipped = verify_directions(curves, counter)
    print(f"  Crossing direction: {ok} correct, {bad} failed ({skipped} discarded)")

    # --- parametric equations ---------------------------------------------------------
    print(f"\nCheck Φ0, Φ1, Φ2 (polynomials) vs direct evaluation: "
          f"max relative error = {verify_phase_polynomials(poly):.2e}")
    ori = verify_orientation(poly)
    print("Orientation rule (sign[t × g] = σ): " +
          ", ".join(f"σ={σ:+d}: {a}/{n}" for σ, (a, n) in ori.items()))
    print()
    report = parametric_report(poly)
    print("\n".join(report))
    with open('parametric_curves.txt', 'w', encoding='utf-8') as fh:
        fh.write("\n".join(report) + "\n")
    print("\n✓ Equations saved to 'parametric_curves.txt'")

    # --- plots ----------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))

    ax1 = axes[0, 0]
    fin = np.isfinite(curves[:, 3])
    des = fin & (curves[:, 3] > 0)
    est = fin & (curves[:, 3] < 0)
    ax1.scatter(curves[des, 0], curves[des, 1], c='crimson', s=4, label='g0>0: increasing τ0 destabilizes')
    ax1.scatter(curves[est, 0], curves[est, 1], c='royalblue', s=4, label='g0<0: increasing τ0 stabilizes')
    sub = np.where(fin)[0][::max(1, fin.sum() // 60)]
    gn = np.hypot(curves[sub, 3], curves[sub, 4])
    ax1.quiver(curves[sub, 0], curves[sub, 1], curves[sub, 3]/gn, curves[sub, 4]/gn,
               color='k', angles='xy', scale=40, width=0.002)
    ax1.set(xlabel='τ₀ (delay in P1)', ylabel='τ₁ (delay in P2)',
            xlim=(0, TAU_MAX), ylim=(0, TAU_MAX),
            title='Crossing curves (arrows: towards Re λ>0)')
    ax1.grid(True, alpha=0.3); ax1.legend(markerscale=3, loc='upper right')

    ax2 = axes[0, 1]
    ng = 60
    grid = np.linspace(1e-3, TAU_MAX, ng)
    Nmap = np.array([[counter(a, b)[0] for a in grid] for b in grid], dtype=float)
    im = ax2.imshow(Nmap, origin='lower', extent=[0, TAU_MAX, 0, TAU_MAX],
                    cmap='RdYlGn_r', aspect='auto', vmin=0)
    plt.colorbar(im, ax=ax2, label='N = # roots with Re λ > 0')
    ax2.scatter(curves[:, 0], curves[:, 1], c='k', s=1, alpha=0.5)
    ax2.set(xlabel='τ₀', ylabel='τ₁', xlim=(0, TAU_MAX), ylim=(0, TAU_MAX),
            title='Regions: N=0 (green) is the stable region')

    # Parametric branches (σ, k, s) drawn with the closed-form equations
    ax4 = axes[1, 0]
    for b in parametric_branches(poly):
        col = 'tab:orange' if b['σ'] > 0 else 'tab:purple'
        for x, y in _segments(b):
            ax4.plot(x, y, color=col, lw=1.8)
        j = int(np.argmin(np.abs(b['ω'] - 0.5 * (b['ω'].min() + b['ω'].max()))))
        if 0 < j < len(b['ω']) - 1:
            ax4.annotate('', xy=(b['τ0'][j + 1], b['τ1'][j + 1]), xytext=(b['τ0'][j], b['τ1'][j]),
                         arrowprops=dict(arrowstyle='->', color=col, lw=1.5))
            ax4.text(b['τ0'][j], b['τ1'][j], f" ({b['σ']:+d},{b['k']},{b['s']})",
                     fontsize=8, color=col)
    for ωb, k, s, t0_, t1_ in turning_points(poly):
        ax4.plot(t0_, t1_, 'k*', ms=10)
    ax4.plot([], [], color='tab:orange', label='σ=+1 (unstable region on the left)')
    ax4.plot([], [], color='tab:purple', label='σ=-1 (unstable region on the right)')
    ax4.plot([], [], 'k*', label='turning point')
    ax4.set(xlabel='τ₀', ylabel='τ₁', xlim=(0, TAU_MAX), ylim=(0, TAU_MAX),
            title='Parametric branches (σ,k,s); arrow = direction of increasing ω')
    ax4.grid(True, alpha=0.3); ax4.legend(loc='upper right', fontsize=8)

    ax3 = axes[1, 1]
    vd = diagnostics[np.isfinite(diagnostics[:, 4])]
    ax3.plot(vd[:, 0], vd[:, 4], 'b-', lw=2)
    ax3.axhline(1, color='r', ls='--', label='Threshold (ratio = 1)')
    ax3.set(ylim=(0, 5), xlabel='ω', ylabel='|Φ0| / √(Φ1²+Φ2²)',
            title='Diagnostic: ratio vs ω')
    ax3.legend(); ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('switching_curves.png', dpi=150)
    print("✓ Plot saved as 'switching_curves.png'")
    plt.show()