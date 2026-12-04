"""CPU-only parser/selection checks, including unchanged historical real log files."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import validate_trtrt_expanded as validation

ROOT = validation.ROOT
HIST_TR = ROOT/'experiments/EXP-127/runs/EXP-127-tr-s2-linkfix-build-20261014/quick/1995840_d2z_1d/plan.txt'
HIST_CASE = ROOT/'experiments/EXP-132/runs/EXP-132-register-exchange-validate-20261102-r2/register-exchange-validation/77760-d2z_1d'


def printed_node(scheme, length, indent, batch=1, factors=None, comment=None, children=()):
    pad = ' '*indent
    rows = [pad+'scheme: '+scheme, pad+'dimension: 1', pad+'batch: '+str(batch),
            pad+'length:  '+' '.join(map(str, length)), pad+'direction: -1',
            pad+'Direct_to_from_Reg: TRY_ENABLE_IF_SUPPORT']
    if comment:
        rows += [pad+'comment: '+comment+'        Leaf-Node: external-kernel configuration: ']
    if factors:
        rows += [pad+'    workgroup_size: 128', pad+'    trans_per_block: 4',
                 pad+'    radices: [ '+' '.join(map(str, factors))+' ]']
    return '\n'.join(rows)+'\n\n'+''.join(children)


def fixture(tr=False, rt=False, recursive=False, inverse=False):
    case = dict(N=65824, func='z2d_1d' if inverse else 'd2z_1d', L=176, R=187,
                merge_tr=tr, merge_rt=rt, recursive_first=recursive)
    leaves = []
    if not tr:
        leaves.append(printed_node('CS_KERNEL_TRANSPOSE', [187,176], 8))
    core_children = []
    if recursive:
        core_children = [printed_node('CS_KERNEL_STOCKHAM_BLOCK_CC', [16,11,187], 12, factors=[4,4]),
                         printed_node('CS_KERNEL_STOCKHAM_BLOCK_RC', [11,16,187], 12, factors=[11])]
    leaves.append(printed_node('CS_L1D_CC' if recursive else 'CS_KERNEL_STOCKHAM', [176,187], 8,
                              factors=None if recursive else [16,11],
                              comment='TRFuseShim: fused CS_KERNEL_TRANSPOSE and following CS_KERNEL_STOCKHAM' if tr else None,
                              children=core_children))
    leaves.append(printed_node('CS_KERNEL_TRANSPOSE', [176,187], 8))
    leaves.append(printed_node('CS_KERNEL_STOCKHAM', [187,176], 8, factors=[11,17],
                              comment='RTFuseShim: fused CS_KERNEL_STOCKHAM and following CS_KERNEL_TRANSPOSE' if rt else None))
    if not rt:
        leaves.append(printed_node('CS_KERNEL_TRANSPOSE', [187,176], 8))
    plan = 'ExecPlan:\n'+printed_node('CS_REAL_TRANSFORM_EVEN', [65824], 0, children=[
        printed_node('CS_L1D_TRTRT', [32912], 4, children=leaves)])+'GridParams\nEnd GridParams\n'
    direction = 'back' if inverse else 'fwd'
    def name(role, merged=False):
        prefix = 'inverse_len_176_SBRR_factors_16_11_wgs_128_tpt_32' if merged else 'transpose_rtc_tile32x32_dim2_dp_CI_CI'
        return prefix+'_trtrt_real_v1_role'+str(role)+'_'+direction+'_N65824_L176_R187'
    names = [name(8, tr)]
    if not tr:
        names += ['ordinary_factors_4_4_wgs_128_tpt_4','ordinary_factors_11_wgs_128_tpt_1'] if recursive else ['ordinary_factors_16_11_wgs_128_tpt_32']
    names += [name(9)]
    if not rt:
        names += ['ordinary_factors_11_17_wgs_128_tpt_32']
    names += [name(10, rt)]
    sources = {name:['actual captured generated source'] for name in names if validation.MARKER.search(name)}
    return case, plan, names, sources


class ParserChecks(unittest.TestCase):
    def dependency_fixture(self, folder):
        dependency = folder/'helper.py'
        dependency.write_text('# fixed test dependency\n')
        manifest = folder/'dependencies.json'
        manifest.write_text(json.dumps(dict(dependencies=[dict(path=str(dependency),
            sha256=hashlib.sha256(dependency.read_bytes()).hexdigest())])))
        settings = dict(dependency_manifest=str(manifest),
                        dependency_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
        return settings, dependency

    def test_accept_matching_dependency_manifest_and_files(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'experiments/EXP-133/artifacts/preflight') as folder:
            settings, _ = self.dependency_fixture(Path(folder))
            validation.check_dependencies(settings)

    def test_reject_changed_dependency_manifest_and_file(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'experiments/EXP-133/artifacts/preflight') as folder:
            settings, dependency = self.dependency_fixture(Path(folder))
            with self.assertRaisesRegex(ValueError, 'manifest differs'):
                validation.check_dependencies(dict(settings, dependency_manifest_sha256='0'*64))
            dependency.write_text('# changed test dependency\n')
            with self.assertRaisesRegex(ValueError, 'dependency differs'):
                validation.check_dependencies(settings)

    def test_true_historical_trtrt_and_collapsed_batch(self):
        case = dict(N=1995840,L=990,R=1008)
        actual = validation.outer_geometry(HIST_TR.read_text(), case)
        self.assertFalse(actual['merge_tr'])
        self.assertFalse(actual['merge_rt'])
        self.assertEqual(actual['first']['axes'], [990])
        self.assertEqual(actual['first']['transforms'], 1008)
        self.assertEqual(actual['last']['axes'], [1008])
        self.assertEqual(actual['last']['transforms'], 990)
        self.assertEqual(actual['last']['radices'], [2,2,2,2,3,3,7])
        self.assertEqual(actual['last']['workgroup_size'], [56])

    def test_true_historical_cc_plan_and_event_correlation(self):
        plan = (HIST_CASE/'metadata/plan.txt').read_text()
        events = json.loads((HIST_CASE/'profile/trace.json').read_text())['traceEvents']
        launches, correlation = validation.inspect_dispatch(plan, events, 'd2z_1d')
        self.assertEqual(correlation['checked_kernel_dispatches'], 80)
        nodes = list(validation.walk(validation.plan_nodes(plan)))
        self.assertEqual([n['scheme'] for n in nodes], ['CS_REAL_TRANSFORM_EVEN','CS_KERNEL_STOCKHAM_BLOCK_CC','CS_KERNEL_STOCKHAM_BLOCK_RC'])
        self.assertEqual(nodes[1]['radices'], [4,10,4])
        self.assertEqual(nodes[1]['workgroup_size'], [192])
        names = [event['name'] for event in launches]
        result = validation.inspect_path(plan, names, {}, dict(N=77760,func='d2z_1d',mode='cc'))
        self.assertEqual(result['mode'], 'cc')

    def test_all_five_classes_both_directions(self):
        for tr, rt, recursive in [(False,False,False),(False,True,False),(True,False,False),(True,True,False),(False,True,True)]:
            for inverse in (False,True):
                with self.subTest(tr=tr,rt=rt,recursive=recursive,inverse=inverse):
                    case, plan, names, sources = fixture(tr,rt,recursive,inverse)
                    result = validation.inspect_path(plan, names, sources, case, plan)
                    self.assertEqual(result['geometry']['recursive_first'], recursive)

    def test_official_batch_collapse_is_equivalent(self):
        case, plan, names, sources = fixture()
        reference = plan.replace('        batch: 1\n        length:  187 176\n',
                                 '        batch: 176\n        length:  187\n')
        # Only alter the row FFT, not transpose dimensions.
        reference = reference.replace('scheme: CS_KERNEL_TRANSPOSE\n        dimension: 1\n        batch: 176\n        length:  187\n',
                                      'scheme: CS_KERNEL_TRANSPOSE\n        dimension: 1\n        batch: 1\n        length:  187 176\n')
        result = validation.inspect_path(plan, names, sources, case, reference)
        self.assertEqual(result['geometry'], result['reference_geometry'])

    def test_reject_actual_tuning_change(self):
        case, plan, names, sources = fixture()
        reference = plan.replace('workgroup_size: 128', 'workgroup_size: 256')
        with self.assertRaisesRegex(ValueError, 'tuning'):
            validation.inspect_path(plan,names,sources,case,reference)

    def test_reject_missing_duplicate_wrong_role_geometry_and_direction(self):
        case, plan, names, sources = fixture()
        variants = [names[:-1], names+[names[-1]],
                    [n.replace('_N65824_', '_N65536_') for n in names],
                    [n.replace('_fwd_', '_back_') for n in names],
                    ['independent_preprocess']+names]
        for wrong in variants:
            with self.subTest(names=wrong), self.assertRaises(ValueError):
                validation.inspect_path(plan,wrong,sources,case,plan)

    def test_reject_missing_unique_actual_rtc_source(self):
        case, plan, names, sources = fixture()
        for blocks in ({},dict(sources,**{names[0]:['version1','version2']})):
            with self.assertRaisesRegex(ValueError,'captured source'):
                validation.inspect_path(plan,names,blocks,case,plan)

    def test_reject_wrong_registered_merge_and_recursion(self):
        case, plan, names, sources = fixture()
        for field in ('merge_tr','merge_rt','recursive_first'):
            wrong = dict(case,**{field:True})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,'registered'):
                validation.inspect_path(plan,names,sources,wrong,plan)

    def test_reject_absent_reference(self):
        case,plan,names,sources = fixture()
        with self.assertRaisesRegex(ValueError,'EXP132 comparison'):
            validation.inspect_path(plan,names,sources,case)


if __name__ == '__main__':
    unittest.main(verbosity=2)
