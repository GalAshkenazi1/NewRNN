import csv, numpy as np, os, collections, sys
RUN = sys.argv[1] if len(sys.argv) > 1 else 'q2v2_mle_20261109T163929'
BASE = "/home/gal-ashkenazi/code/RNN Research/NewRNN/research-new/q2_critical_gain/v2/results"
rows = list(csv.DictReader(open(f'{BASE}/{RUN}/units.csv')))

def load(a, r):
    return np.load(f'{BASE}/{RUN}/probes/probe_a{a}_r{r}.npz')

Z = 2.0  # significance threshold in units of se
out = []
for rec in rows:
    a, r = rec['alpha'], rec['realization']
    p = f'{BASE}/{RUN}/probes/probe_a{a}_r{r}.npz'
    if not os.path.exists(p): continue
    d = load(a, r); g, m, s = d['probe_gains'], d['probe_mles'], d['probe_ses']
    s = np.where(s > 0, s, np.nan)
    z = m / s
    sig_pos = z > Z          # confidently positive
    sig_neg = z < -Z         # confidently negative
    # the FIRST crossing the code used: first i with m[i]<=0<m[i+1]
    first = None
    for i in range(len(m) - 1):
        if m[i] <= 0 < m[i+1]:
            first = i; break
    # is that first crossing resolved? requires the positive side to be significant
    first_resolved = (first is not None) and bool(sig_pos[first+1])
    # is there a CONFIDENTLY negative probe ABOVE a confidently positive one?
    genuine_nonmono = False
    for i in range(len(m)):
        if sig_pos[i]:
            if any(sig_neg[j] for j in range(i+1, len(m))): genuine_nonmono = True
            break
    out.append(dict(alpha=float(a), r=int(r), sc=int(rec['n_sign_changes']),
                    nm=rec['not_mono'] == 'true', ratio=float(rec['ratio']) if rec['ratio'] not in ('','NaN') else float('nan'),
                    first_resolved=first_resolved, genuine=genuine_nonmono,
                    first_idx=first, gains=g, mles=m, ses=s))

multi = [o for o in out if o['nm'] or o['sc'] > 1]
print(f'RUN {RUN}: {len(out)} units, {len(multi)} flagged not_mono/multi-crossing')
print()
noise_only = [o for o in multi if not o['genuine']]
genuine    = [o for o in multi if o['genuine']]
print(f'  GENUINE non-monotonic (a confidently +ve probe followed by a confidently -ve one): {len(genuine)}')
print(f'  NOISE-ONLY flags (all sign flips within {Z}*se of zero):                           {len(noise_only)}')
print()
unres = [o for o in out if o['first_idx'] is not None and not o['first_resolved']]
print(f'  units whose REPORTED g*_MLE rests on an unresolved (|MLE|<{Z}se) first crossing: {len(unres)}/{len(out)}')
print()
print('  genuine non-monotonic units by alpha:')
cg = collections.Counter(o['alpha'] for o in genuine); ct = collections.Counter(o['alpha'] for o in out)
for a in sorted(ct): print(f'    alpha={a:<5} {cg.get(a,0):2}/{ct[a]:2} ({cg.get(a,0)/ct[a]*100:5.1f}%)')
print()
print('  unresolved-first-crossing units by alpha:')
cu = collections.Counter(o['alpha'] for o in unres)
for a in sorted(ct): print(f'    alpha={a:<5} {cu.get(a,0):2}/{ct[a]:2} ({cu.get(a,0)/ct[a]*100:5.1f}%)')
np.save('/tmp/claude-1000/-home-gal-ashkenazi-code-RNN-Research-NewRNN/78e37d76-cd47-487b-bae6-1906b2990768/scratchpad/classified.npy', np.array(out, dtype=object), allow_pickle=True)
