"""Focused tiny/mocked checks for the integrated Ginsburg array interface."""
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sim import experiments as exp
from sim import plot_results as plots
from sim.solvers import run_pgd

ROOT = Path(__file__).resolve().parents[1]


def tiny(regime='tall'):
    c = exp.load_config(ROOT / f'configs/ginsburg_{regime}.yaml')
    c.update(n=6, m=12 if regime == 'tall' else 3, k=3)
    for phase in ('calibration', 'evaluation'):
        c[phase].update(updates=2, repeat_indices=c[phase]['repeat_indices'][:2])
    c['calibration']['alpha_candidates'] = [.1, .2]
    return c


class TestGinsburg(unittest.TestCase):
    def test_settings_workloads_and_disjoint_seeds(self):
        for regime, m, seed, bounds in [('tall',1920,2026102801,(.0625,4)), ('fat',120,2026102802,(.5,32))]:
            c = exp.load_config(ROOT / f'configs/ginsburg_{regime}.yaml')
            self.assertEqual([c[k] for k in ('n','m','k','L','seed')], [480,m,24,32,seed])
            self.assertEqual((c['sigma_z2'],c['x_min'],c['x_max']), (16,.5,1.5))
            np.testing.assert_array_equal(c['calibration']['alpha_candidates'],np.geomspace(*bounds,20))
            self.assertEqual(c['calibration']['repeat_indices'],list(range(10)))
            self.assertEqual(c['evaluation']['repeat_indices'],list(range(100,200)))
            self.assertEqual(len(exp.trajectory_pairs(c,'calibration'))*4,80)
            self.assertEqual(len(exp.trajectory_pairs(c,'evaluation',.75))*4,8)
            self.assertEqual(c['evaluation']['updates'],100)
            self.assertEqual(c['calibration']['updates'],100)

    def test_alphas_required_and_no_output_overwrite(self):
        with tempfile.TemporaryDirectory() as root, patch.object(exp,'generate_dataset') as generate:
            for alpha in (None,0,-1,np.nan,np.inf):
                with self.assertRaises(ValueError):
                    exp.run_dataset(tiny(),root,'eval','evaluation',0,alpha=alpha,calibration_run='cal')
            with self.assertRaises(ValueError):
                exp.run_dataset(tiny(),root,'eval','evaluation',0,alpha=.75)
            generate.assert_not_called()

    def test_preparation_pairing_incremental_results_and_aggregation(self):
        for regime in ('tall','fat'):
            c=tiny(regime)
            with tempfile.TemporaryDirectory() as root, patch('sys.stdout',new_callable=io.StringIO), \
                 patch.object(exp,'prepare_tall_likelihood',wraps=exp.prepare_tall_likelihood) as prepare, \
                 patch.object(exp,'generate_dataset',wraps=exp.generate_dataset) as generate, \
                 patch.object(exp,'run_pgd',wraps=run_pgd) as solve, \
                 patch('numpy.linalg.qr',wraps=np.linalg.qr) as qr, \
                 patch.object(plots,'save_array_figure',side_effect=lambda fig,*args: plots.plt.close(fig)):
                exp.run_dataset(c,root,'cal','calibration',0)
                self.assertEqual(generate.call_count,1)
                self.assertEqual(solve.call_count,8)
                self.assertEqual(prepare.call_count,1 if regime=='tall' else 0)
                self.assertEqual(qr.call_count,32 if regime=='tall' else 0)
                cache=solve.call_args.kwargs['prepared_tall']
                for call in solve.call_args_list:
                    self.assertIs(call.kwargs['prepared_tall'],cache)
                    self.assertIs(call.args[1],solve.call_args.args[1])
                for a,b in zip(solve.call_args_list[:4],solve.call_args_list[4:]):
                    np.testing.assert_array_equal(a.args[0],b.args[0])
                with self.assertRaises(FileExistsError):
                    exp.run_dataset(c,root,'cal','calibration',0)
                with self.assertRaises(ValueError):
                    plots.aggregate_arrays(c,root,'cal','calibration')
                exp.run_dataset(c,root,'cal','calibration',1)
                means=plots.aggregate_arrays(c,root,'cal','calibration')
                self.assertEqual(len(means),8)
                phase=Path(root)/'cal/calibration'/regime
                rows=[]
                for leaf in phase.glob('dataset_*'):
                    with (leaf/'trajectories.csv').open() as f:
                        rows.extend(csv.DictReader(f))
                for (method,alpha,start),values in means.items():
                    expected=np.mean([float(r['final_amplitude_mse']) for r in rows if r['initialization']==start and float(r['alpha'])==alpha])
                    self.assertAlmostEqual(values[-1,0],expected)
                with self.assertRaises(FileExistsError):
                    plots.aggregate_arrays(c,root,'cal','calibration')
                for index in range(2):
                    exp.run_dataset(c,root,'eval','evaluation',index,alpha=.75,calibration_run='cal')
                evaluated=plots.aggregate_arrays(c,root,'eval','evaluation')
                self.assertEqual(len(evaluated),8)
                self.assertNotIn('pgd_g',{key[0] for key in evaluated})
                settings=json.loads((Path(root)/'eval/evaluation'/regime/'dataset_000/settings.json').read_text())
                self.assertEqual(settings['calibration_run'],'cal')
                self.assertEqual(settings['selected_alpha'],.75)
                self.assertEqual(settings['seed_entropy'],[c['seed'],100])
                self.assertEqual(settings['stream_seeds']['initialization']['spawn_key'],[4])
                # A copied dataset is rejected, without inspecting/reconstructing NPZ contents.
                shutil.copytree(phase/'dataset_000',phase/'dataset_copy')
                shutil.rmtree(phase/'aggregate')
                with self.assertRaisesRegex(ValueError,'Duplicate dataset'):
                    plots.aggregate_arrays(c,root,'cal','calibration')
                shutil.rmtree(phase/'dataset_copy')
                path=phase/'dataset_000/iterations.csv'
                with path.open('a') as f:
                    f.write(path.read_text().splitlines(keepends=True)[-1])
                with self.assertRaisesRegex(ValueError,'Duplicate or unexpected iteration'):
                    plots.aggregate_arrays(c,root,'cal','calibration')

    def test_submission_resources_and_interface(self):
        script=ROOT/'scripts/experiment_ginsburg.sbatch'
        text=script.read_text()
        for directive in ('--account=stats','--nodes=1','--ntasks=1','--cpus-per-task=16','--mem=8G','--time=04:00:00','--output=gd-experiment-%A_%a.log'):
            self.assertIn('#SBATCH '+directive,text)
        self.assertIn('python -m sim.experiments',text)
        self.assertIn('--cpu-bind=verbose,cores',text)
        self.assertIn('SLURM_CPUS_PER_TASK',text)
        subprocess.run(['bash','-n',str(script)],check=True)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'activate').write_text('export GD_TEST_ACTIVE=yes\n')
            stub=root/'srun'
            stub.write_text('#!/bin/bash\nset -eu\n[[ "$GD_TEST_ACTIVE" == yes ]]\nprintf "%s\\n" "$@" "$OMP_NUM_THREADS" "$OPENBLAS_NUM_THREADS" > "$GD_TEST_CAPTURE"\n')
            stub.chmod(0o755)
            for cpus in ('16','6'):
                env=dict(os.environ,PATH=str(root)+os.pathsep+os.environ['PATH'],SLURM_SUBMIT_DIR=str(root),SLURM_ARRAY_TASK_ID='3',SLURM_CPUS_PER_TASK=cpus,GD_BENCH_ACTIVATE=str(root/'activate'),GD_TEST_CAPTURE=str(root/'args'))
                subprocess.run(['bash',str(script),'configs/ginsburg_tall.yaml','--phase','calibration','--run-id','cal','--resume'],env=env,check=True)
                self.assertEqual((root/'args').read_text().splitlines(),['--ntasks=1',f'--cpus-per-task={cpus}','--cpu-bind=verbose,cores','python','-m','sim.experiments','--dataset-index','3','configs/ginsburg_tall.yaml','--phase','calibration','--run-id','cal','--resume',cpus,cpus])


if __name__=='__main__':
    unittest.main()
