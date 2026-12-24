"""Dataset-free smoke test for both extraction pipelines."""
import numpy as np
import hopc
import extract_uwa_v2
import extract_v2

def main():
    rng = np.random.default_rng(2)
    depth = np.zeros((9, 64, 64), np.float32)
    for t in range(9):
        depth[t, 8:56, 8:56] = 1000 + rng.normal(0, 12, (48, 48)) + np.arange(48)[None, :] * 2
    for extract, camera, args in [(extract_uwa_v2.extract, 'uwa', ()), (extract_v2.extract, 'gesture', (extract_v2.GEOMETRY['A'],))]:
        height = hopc.subject_height(hopc.pointcloud(depth, hopc.CAMERA[camera]), depth > 0)
        z = extract(depth, height, *args)
        assert z['hol_653p'].shape == (5400,)
        assert z['stkd'].shape == (600,)
        assert z['loc_rot1'].shape[1] == 720 and len(z['loc_rot1']) > 0
        assert all(np.isfinite(v).all() for v in z.values())
        print(camera, 'passed')

if __name__ == '__main__':
    main()
