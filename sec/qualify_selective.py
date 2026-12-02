"""Actual-device admission for the retained packed graph and sparse load mask."""
from fractions import Fraction as F
import numpy as np
from sec.contracts import TapeKey, TapeCursor
from sec.oracles import CpuHeadOracle, prepared_target_fingerprint
from sec.random_tape import gumbel_interval
from sec.selective_runtime import SelectiveRuntime


def check_selective_case(asset, hidden, emulator, checks):
    oracle = CpuHeadOracle(asset)
    # Capture the target BEFORE independently checking these fixture bounds.
    # Qualification exposes intervals only and never enables token issuance.
    from sec.certificates import verify_residual_bounds
    from sec.pack import decode_codes
    target = prepared_target_fingerprint(asset)
    original = np.pad(asset.original_rows, ((0, 0), (0, asset.d_padded - asset.d)))
    codes = decode_codes(asset.packed_codes, asset.bits, asset.d_padded)
    verify_residual_bounds(original, codes, asset.scales, asset.affine_biases, asset.residual_norm_up)
    oracle.seal_prepared_sketch(asset, target)
    packed, _ = emulator.emulate(asset, hidden, 'rne_ftz', 'scalar-radius')
    original, _ = emulator.emulate(asset, hidden, 'rne_ftz', 'scalar-radius', original=True)
    exact = oracle.exact_dyadic_rows(hidden, asset.support_row_ids, asset)
    for rows_per_group in (1, 2, 4, 8):
        control=None
        for group_indexing in ('division','shift'):
            runtime = SelectiveRuntime(asset, {'qualification_mode': True, 'rows_per_group': rows_per_group, 'group_indexing':group_indexing}, oracle)
            try:
                scan = runtime.packed_scan(hidden, 2**64 - 1, 2**100 + 7, 0x3f800000, debug=True)
                assert scan['logits'].tolist() == [[float(v) for v in row[:2]] for row in packed]
                snapshots=[(scan['logits'].tobytes(),scan['scores'].tobytes(),scan['count'],scan['token'],
                    runtime.view(9,np.uint32,(asset.V+asset.d_padded//asset.group_size,)).tobytes(),
                    runtime.view(10,np.uint32,(asset.V,)).tobytes(),runtime.view(18,np.uint32,(asset.V,)).tobytes())]
                checks['packed_device_graph_matches'] += asset.V
                for i in range(asset.V):
                    noise, _ = gumbel_interval(TapeCursor(TapeKey(2**100 + 7, 2**64 - 1, i, 'gumbel', 1), 0, b''), 128)
                    assert F(float(scan['scores'][i, 0])) <= exact[i] + noise.lo
                    assert F(float(scan['scores'][i, 1])) >= exact[i] + noise.hi
                    checks['packed_score_enclosures'] += 1
                for ids in ((), (1,), (0, 2, 3), tuple(range(asset.V))):
                    runtime.packed_scan(hidden, 2**64 - 1, 2**100 + 7, 0x3f800000)
                    runtime.view(10, np.uint32, (asset.V,))[:] = 0
                    runtime.view(10, np.uint32, (asset.V,))[list(ids)] = 1
                    fine = runtime.masked_refine(debug=True)
                    loaded = tuple(i for i in ids if not runtime.zero_rho[i])
                    assert tuple(np.flatnonzero(runtime.view(18, np.uint32, (asset.V,)))) == loaded
                    assert set(fine['contenders']).issubset(ids)
                    for i in ids:
                        expected = packed[i][:2] if i not in loaded else (max(packed[i][0], original[i][0]), min(packed[i][1], original[i][1]))
                        assert fine['logits'][i].tolist() == [float(v) for v in expected]
                        assert expected[0] <= exact[i] <= expected[1]
                        checks['masked_device_graph_matches'] += 1
                    snapshots.append((fine['logits'].tobytes(),fine['scores'].tobytes(),fine['count'],fine['token'],
                        runtime.view(9,np.uint32,(asset.V+asset.d_padded//asset.group_size,)).tobytes(),
                        runtime.view(10,np.uint32,(asset.V,)).tobytes(),runtime.view(18,np.uint32,(asset.V,)).tobytes()))
                    checks['masked_cases'] += 1
                if group_indexing=='division':control=snapshots
                else:
                    assert snapshots==control
                    checks['indexing_bitwise_cases']=checks.get('indexing_bitwise_cases',0)+len(snapshots)
            finally:
                runtime.close()
