"""Reproduce Eqs. (4), (6), (12) in the supplied Donier et al. PDF."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def save(path, columns, *values):
    np.savetxt(path, np.column_stack(values), delimiter=",", header=columns, comments="", fmt="%.16g")


def amplitudes(r, nodes):
    # q = sqrt((1-sqrt(u))/(1+sqrt(u))) removes the endpoint singularity.
    x, w = np.polynomial.legendre.leggauss(nodes)
    q = (x + 1) / 2
    weights = w * (1-q*q) / ((1+q*q)**2 * np.sqrt(np.pi))

    def rhs(a):
        return r * (np.exp(-((a[:, None]*q/2)**2)) @ weights)

    lo, hi = np.zeros_like(r), r / np.sqrt(np.pi)
    for _ in range(60):
        mid = (lo + hi) / 2
        below = mid < rhs(mid)
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    a = (lo+hi)/2
    return a, np.max(np.abs(rhs(a)/a-1))


def calculate(c, out):
    r = np.geomspace(c['r_min'], c['r_max'], c['points'])
    a, residual = amplitudes(r, c['quadrature_nodes'])
    refined, _ = amplitudes(r, 2*c['quadrature_nodes'])
    ratio = a / np.sqrt(r)
    D,J,T = (c[k] for k in ('D','J','T'))
    save(out/'scaling.csv', 'r,A,Y,m0,Q,I', r,a,ratio,r*J,r*J*T,a*np.sqrt(D*T))
    y = np.linspace(-3,3,601)
    gamma = np.sqrt(c['stationary_nu']/D)
    phi = np.sign(y)*J/(D*gamma)*np.expm1(-gamma*abs(y))
    save(out/'book.csv','y,phi,phi_linear',y,phi,-J*y/D)
    rates = np.array(c['trajectory_rates'], dtype=float)
    amps, _ = amplitudes(rates,c['quadrature_nodes'])
    tau = np.linspace(0,1,c['trajectory_intervals']+1)
    trajectories = np.vstack([np.column_stack((np.full_like(tau,r0),tau,tau*T,
                             A*np.sqrt(D*T*tau),np.sqrt(tau))) for r0,A in zip(rates,amps)])
    save(out/'execution.csv','r,t_over_T,t,y,y_over_yT',*trajectories.T)
    with open('reference/fig2_readings.csv') as f, (out/'comparison.csv').open('w') as dest:
        writer=csv.writer(dest)
        writer.writerow(['panel','r','pdf_approx','computed','relative_difference_pct'])
        for row in csv.DictReader(f):
            v=float(row['r'])
            result=amplitudes(np.array([v]),c['quadrature_nodes'])[0][0]
            if row['panel']=='left':
                result/=np.sqrt(v)
            ref=float(row['reading'])
            writer.writerow([row['panel'],v,ref,result,100*(result/ref-1)])
    central=(phi[301]-phi[299])/(y[301]-y[299])
    checks=dict(residual=float(residual), refinement=float(max(abs(refined/a-1))),
                weak_ratio=float(a[0]*np.sqrt(np.pi)/r[0]),strong_ratio=float(ratio[-1]/np.sqrt(2)),
                central_slope=float(central), expected_slope=-J/D, odd_error=float(max(abs(phi+phi[::-1]))))
    if not (checks['refinement']<1e-10 and residual<1e-10 and abs(checks['weak_ratio']-1)<.01
            and abs(checks['strong_ratio']-1)<.01 and checks['odd_error']<1e-12
            and abs(central/(-J/D)-1)<.01):
        raise RuntimeError(checks)
    (out/'checks.json').write_text(json.dumps(checks,indent=2))


if __name__=='__main__':
    config=Path(sys.argv[1])
    c=json.loads(config.read_text())
    target=Path('runs')/c['run_id']
    if target.exists():
        raise SystemExit(f'{target} already exists. Use a fresh run_id to recalculate.')
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging=Path(tmp)/'result'
        staging.mkdir()
        calculate(c,staging)
        shutil.copyfile(config,staging/'config.json')
        version=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True)
        (staging/'log.txt').write_text(f"python src/base.py {config}\nCode: {version.stdout.strip() or 'source archive'}\n"
             f"UTC: {datetime.now(timezone.utc).isoformat()}\nInput: Donier et al. PDF 2015-03-03, eqs. 4–6,12.\n"
             "Environment: requirements.txt. Checks passed. Pending independent review. PDF readings approximate.\n")
        staging.rename(target)
