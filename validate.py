"""Check the code: python validate.py

First the neyts mode (numbers quoted in the paper, cross-checks, stress cases),
then, from validate_device.py, the device mode and that the neyts mode is
unchanged.
"""
import numpy as np

from config import Params
from microcavity.dipole import Cavity
from microcavity.quantities import TotalPower
from microcavity import modes, quantities as q


def row(name, value, ref, label="paper: "):
    print(f"{name:38s} {value:8.3f}   {label}{ref}")


p = Params()
cav = Cavity(p)
coef = cav.coefficients(np.array([0.0]))
row("|r_e,-| at normal incidence", abs(coef["TE", "-"][0][0]), 0.897)
row("|r_e,+| at normal incidence", abs(coef["TE", "+"][0][0]), 0.394)

homogeneous = Cavity(Params(n_plus=p.n_e, n_minus=p.n_e))
d = homogeneous.thickness(1.0)
row("F in infinite medium", q.TotalPower(homogeneous, d / 2)(d, d / 2)[0], 1.0)

res = q.angular_pattern(p)
row("F at n_e d/lambda = 0.73", res["F"], 0.817)
d = cav.thickness(0.73)
row("E_appl (radiative) at 0.73, z-=d", q.emission_out(cav, d, d)[0] / res["F"], 0.38)
row("P(0) in ZnS, TM+TE (1/sr)", res["TM"][0] + res["TE"][0], 0.572)
row("P(0) in air (1/sr)", q.perpendicular_intensity(cav, d, d)[0] / res["F"], 0.108)

fine = Params(n_ramp=240, n_panel=96, n_evanescent=1600)
row("F with 4x finer grid", q.angular_pattern(fine)["F"], f"{res['F']:.3f} (default grid)")


def total(d_scaled=0.73, frac=0.5, **kw):
    c = Cavity(Params(**kw))
    d = c.thickness(d_scaled)
    return q.TotalPower(c, 0.5 * min(frac, 1 - frac) * d)(d, frac * d)[0]


def mode_sum(d_scaled, frac, **kw):
    """Independent route: real-axis continuum plus the Eq. (40) mode sum."""
    c = Cavity(Params(**kw))
    d = c.thickness(d_scaled)
    th = (np.arange(20000) + 0.5) * np.pi / 40000
    k = c.ke * np.sin(th)
    w = 2 * c.ke ** 2 * np.sin(th) * np.cos(th) * np.pi / 40000
    cont = c.total_density(k, c.coefficients(k), d, frac * d)[0] @ w
    return cont + modes.guided_power(c, d, frac * d)[0]


print("\nLoss-free glass substrate: contour integral vs. Eqs. (39, 40)")
for d_s, frac, ori in ((0.73, .5, "random"), (0.73, .5, "perpendicular"),
                       (0.73, .5, "parallel"), (0.3, .2, "random"), (1.8, .8, "random")):
    kw = dict(n_minus=1.5, orientation=ori)
    row(f"d={d_s} z/d={frac} {ori}", total(d_s, frac, **kw),
        f"{mode_sum(d_s, frac, **kw):.3f}", label="mode sum ")

print("\nModes evanescent in the emitter: loss-free vs. loss 1e-4")
for name, a, b in (("high-index layer", dict(layers_plus=[(2.8, 100)]),
                    dict(layers_plus=[(2.8 + 1e-4j, 100)])),
                   ("surface plasmon", dict(n_minus=6j), dict(n_minus=1e-4 + 6j))):
    row(name, total(frac=0.2, **a), f"{total(frac=0.2, **b):.3f}", label="loss 1e-4 ")

print("\nLoss-free energy balance: F = escaping plane waves + guided modes")
for n_m in (1.0, 1.5, 2.0):
    p = Params(n_minus=n_m)
    c = Cavity(p)
    d = c.thickness(0.73)
    z = 0.3 * d
    escaped = 0.0
    for side, n_out in (("+", p.n_plus), ("-", p.n_minus)):
        k_max = np.real(n_out) * c.k0
        th = (np.arange(4000) + 0.5) * np.pi / 8000
        k = k_max * np.sin(th)
        K = c.directed_density(k, c.coefficients(k), d, z, side)
        escaped += (K["TM"] + K["TE"])[0] @ (2 * k_max ** 2 * np.sin(th) * np.cos(th)) * np.pi / 8000
    row(f"n_minus = {n_m}", total(0.73, 0.3, n_minus=n_m),
        f"{escaped + modes.guided_power(c, d, z)[0]:.3f}", label="escape+modes ")

# --- 40 stress cases: contour integral vs. dense real-axis integration -------
# A small loss (3e-3) in the dielectrics keeps the brute-force reference valid.
print("\nStress cases: contour vs. brute force, 2x path reach, shallower path")


def stress_contour(p,s,frac,**kw):
    c=Cavity(p); d=c.thickness(s)
    return float(TotalPower(c,.5*min(frac,1-frac)*d,d,**kw)(d,frac*d)[0])
def brute_force(p,s,frac,n=300000):
    """independent: dense real-axis quadrature"""
    c=Cavity(p); d=c.thickness(s); top=18/(min(frac,1-frac)*d)
    marks=[abs(np.real(m))*c.k0 for m in [p.n_plus,p.n_minus,p.n_e]]
    edges=sorted({0,top,*[m for m in marks if 0<m<top]}); tot=0
    for a,b in zip(edges[:-1],edges[1:]):
        u=(np.arange(n)+.5)/n; k=a+(b-a)*(1-np.cos(np.pi*u))/2; w=(b-a)*np.pi*np.sin(np.pi*u)/n*k
        for i in range(0,n,100000):
            kk=k[i:i+100000]; tot+=c.total_density(kk,c.coefficients(kk),d,frac*d)[0]@w[i:i+100000]
    return float(tot)

bad = []
def check(name,p,s,frac):
    a,b=stress_contour(p,s,frac),brute_force(p,s,frac)
    wide=stress_contour(p,s,frac,reach=2.0); shallow=stress_contour(p,s,frac,depth=.02)
    err=max(abs(a-b),abs(a-wide),abs(a-shallow))/abs(b)
    print(f"{name:34s} contour {a:9.4f} brute {b:9.4f} 2x-reach {wide:9.4f} shallow {shallow:9.4f}")
    if err>2e-3: bad.append((name,round(err,4)))

L=3e-3
for t in (50,20,10,5):
    check(f"Ag-like film {t} nm on glass side",Params(layers_minus=[(L+4j,t)],n_minus=1.5),.73,.2)
    check(f"metal film {t} nm, plus side",Params(layers_plus=[(.05+3j,t)],n_minus=1.5),.73,.7)
check("metal-emitter-metal, thin gap",Params(n_plus=.05+4j,n_minus=.05+4j),.1,.5)
check("metal-spacer-metal 10 nm",Params(layers_minus=[(1.5,10),(.05+4j,30)],n_minus=1.5),.5,.3)
rng=np.random.default_rng(1)
def idx():
    return complex(rng.uniform(.05,.5),rng.uniform(2,7)) if rng.random()<.3 else complex(rng.uniform(1,3.2),L)
for i in range(30):
    p=Params(n_e=float(rng.uniform(1.4,2.6)),n_plus=float(rng.uniform(1,2)),n_minus=idx(),
             layers_plus=[(idx(),float(rng.uniform(15,300))) for _ in range(rng.integers(0,3))],
             layers_minus=[(idx(),float(rng.uniform(15,300))) for _ in range(rng.integers(0,3))],
             orientation=["random","perpendicular","parallel"][i%3])
    check(f"random #{i}",p,float(rng.uniform(.15,2)),float(rng.uniform(.1,.9)))
print("\nDisagreements > 0.2%:", bad or "none")

import subprocess, sys                                             # noqa: E402
from pathlib import Path                                           # noqa: E402
import validate_device                                             # noqa: E402

bad += validate_device.run()
print("\nOption 4 (trajectory inversion)", flush=True)
# a separate process, because it uses worker processes that would import this script again
if subprocess.run([sys.executable, str(Path(__file__).with_name("validate_inversion.py"))]).returncode:
    bad.append("validate_inversion.py")
if bad:
    raise SystemExit(1)
