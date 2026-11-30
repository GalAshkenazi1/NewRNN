# Predicted upper edge of the Lyapunov bulk for r(n+1)=tanh(W r(n)), W=g N^{-1/a} X, X ~ SaS (char exp(-|k|^a)).
#   sigma:  sigma^a = g^a E|tanh(sigma X)|^a                         (heavy-tailed mean-field, one time)
#   rho(th) = g^a C_a  Int dx |tanh x|^{a-2th} sech^{4th}(x) Q_th(x)   (rank-one path operator)
#   Q_th(x) = Int dc |c|^{s-1} p_sigma(x-c),  s = 2th - a
#   lambda_edge = min_{a/2 < th <= min(1,(a+1)/2)} log rho(th) / (2 th)
import numpy as np, json, sys, os
from scipy.integrate import quad
from scipy.special import gamma
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

def cms(a, n, rng):
    th = (rng.random(n) - 0.5) * np.pi
    E = rng.exponential(size=n)
    if a == 1.0:
        return np.tan(th)
    return np.sin(a*th) / np.cos(th)**(1/a) * (np.cos(th*(1-a)) / E)**((1-a)/a)

_X = {}
def Xs(a):
    if a not in _X:
        _X[a] = cms(a, 4_000_000, np.random.default_rng(12345))
    return _X[a]

def C(a):  # Levy-measure constant of unit SaS: nu(dx) = C|x|^{-1-a} dx
    return gamma(1+a) * np.sin(np.pi*a/2) / np.pi

def solve_sigma(g, a):
    X = Xs(a); s = 1.0
    for _ in range(500):
        new = g * np.mean(np.abs(np.tanh(s*X))**a)**(1/a)
        if abs(new - s) < 1e-10: break
        s = 0.5*s + 0.5*new
    return s

def I_s(y, s, a):  # Int_0^inf q^{-s} exp(-q^a) cos(q y) dq
    if y == 0.0:
        return gamma((1-s)/a)/a
    p1 = quad(lambda q: np.exp(-q**a)*np.cos(q*y), 0, 1, weight='alg', wvar=(-s, 0), limit=500)[0]
    p2 = quad(lambda q: q**(-s)*np.exp(-q**a), 1, np.inf, weight='cos', wvar=y, limit=500)[0]
    return p1 + p2

def Qfun(s, a, sig):
    xs = np.concatenate([np.linspace(0, 3, 121), np.linspace(3.05, 30, 140)])
    pref = 2*gamma(s)*np.cos(np.pi*s/2)/np.pi * sig**(s-1)
    vals = np.array([pref*I_s(x/sig, s, a) for x in xs])
    return CubicSpline(xs, vals)

def rho(th, g, a, sig, iid=False):
    s = 2*th - a
    Q = Qfun(s, a, sig)
    e = a - 2*th
    def f(x):
        t = np.tanh(x)/x if x > 0 else 1.0
        return t**e * np.cosh(x)**(-4*th) * Q(x)
    if iid:  # one step from the stationary law instead of the Perron root
        b = 2*quad(lambda x: np.cosh(x)**(-4*th)*Q(x), 0, 30, limit=300)[0]
        A = np.mean(np.abs(np.tanh(sig*Xs(a)))**e)
        return g**a * C(a) * A * b
    return 2 * g**a * C(a) * quad(f, 0, 30, weight='alg', wvar=(e, 0), limit=300)[0]

def edge(g, a, nth=24, iid=False, sigma=None):
    sig = solve_sigma(g, a) if sigma is None else sigma
    if a == 2.0:  # Gaussian limit (variance 2g^2/N in this convention): Molgedey et al.
        x = sig*Xs(a)
        return dict(sigma=sig, lam=0.5*np.log(2*g**2*np.mean(np.cosh(x)**-4)), th=1.0, lam_annealed=None)
    lo, hi = a/2, min(1.0, (a+1)/2)
    ths = np.linspace(lo + 0.02*(hi-lo), hi - (1e-9 if hi == 1.0 and a > 1 else 0.02*(hi-lo)), nth)
    vals = np.array([np.log(rho(t, g, a, sig, iid))/(2*t) for t in ths])
    i = int(np.argmin(vals))
    return dict(sigma=sig, lam=float(vals[i]), th=float(ths[i]),
                lam_annealed=float(vals[-1]) if (a > 1 and hi == 1.0) else None,
                curve=[(float(t), float(v)) for t, v in zip(ths, vals)])

if __name__ == "__main__":
    out = []
    for a in [2.0, 1.5, 1.0]:
        for g in [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
            r = edge(g, a)
            r_iid = edge(g, a, iid=True) if a < 2 else r
            medX = float(np.median(np.abs(Xs(a))))
            rec = dict(alpha=a, g=g, sigma=r['sigma'], med_abs_h_pred=r['sigma']*medX,
                       lam=r['lam'], th=r['th'], lam_annealed=r['lam_annealed'], lam_iid=r_iid['lam'])
            print(json.dumps(rec)); sys.stdout.flush()
            out.append(rec)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "theory_results.json"), "w"), indent=1)
