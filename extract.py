"""Resumable feature extraction: one .npz per sequence; re-run until it prints 'remaining 0'."""
import argparse, json, os, time
import numpy as np
import hopc

ap = argparse.ArgumentParser()
ap.add_argument('dataset', choices=['gesture', 'uwa'])
ap.add_argument('data', help='folder with the .mat depth files')
ap.add_argument('out')
ap.add_argument('--sigma', type=float, help='support radius as a fraction of subject height')
ap.add_argument('--holistic-only', action='store_true')
ap.add_argument('--no-prune', action='store_true', help='holistic without the eigen-ratio rules')
ap.add_argument('--budget', type=float, default=1e9, help='stop starting new files after this many seconds')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
load = hopc.load_uwa if a.dataset == 'uwa' else hopc.load_gesture
seqs = hopc.list_sequences(a.dataset, a.data)
t0, left = time.time(), 0
heights = {}
if a.dataset == 'uwa':
    cache = os.path.join(a.out, 'heights.json')
    if not os.path.exists(cache):
        json.dump(hopc.uwa_heights(seqs), open(cache, 'w'))
    heights = json.load(open(cache))
for name, path, *_ in seqs:
    dst = os.path.join(a.out, name + '.npz')
    if os.path.exists(dst):
        continue
    if time.time() - t0 > a.budget:
        left += 1
        continue
    kw = {'theta': 0} if a.no_prune else {}
    res = hopc.extract(load(path), a.dataset, sigma=a.sigma, height=heights.get(name),
                       want=('holistic',) if a.holistic_only else ('holistic', 'local'), **kw)
    np.savez(dst + '.tmp.npz', **res)
    os.replace(dst + '.tmp.npz', dst)
print(f'total {len(seqs)} remaining {left} elapsed {time.time() - t0:.0f}s')
