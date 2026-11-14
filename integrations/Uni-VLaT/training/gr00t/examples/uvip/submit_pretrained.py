"""Queue pretrained Teacher labels and dependent UVIP Students, no Teacher runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    registry_path = output / 'registry.json'
    if registry_path.exists():
        raise ValueError('Registry already exists; inspect existing jobs before submitting')
    scripts = source / 'training/gr00t/examples/uvip'
    recipes = sorted((scripts / 'pretrained').glob('*.json'))
    if len(recipes) != 3:
        raise ValueError('Expected exactly the three archived ours Teachers')
    (output / 'logs').mkdir(parents=True, exist_ok=True)
    registry = {'source': str(source), 'output': str(output), 'jobs': [],
                'mode': 'archived_teacher_labels_then_stage2', 'teacher_jobs': 0}
    env = dict(os.environ, UVIP_REPO=str(source), UVIP_OUTPUT_ROOT=str(output),
               UVIP_GATE_ROOT=str(output),
               UVIP_ARCHIVE_ROOT='/data/wangzihao/archives/univlat_uvip/' + output.name)

    def submit(name, script, *, gpus, formal, dependencies=(), extra=()):
        cmd = ['sbatch', '--parsable', '--job-name=' + name, '--gres=gpu:' + str(gpus),
               '--account=' + ('yangyc' if formal else 'overload'),
               '--qos=' + ('user_wangzihao' if formal else 'overload'),
               '--output=' + str(output / 'logs' / (name + '-%j.out'))]
        if gpus == 1:
            cmd += ['--cpus-per-task=8', '--mem=96G']
        if dependencies:
            cmd += ['--dependency=afterok:' + ':'.join(map(str, dependencies)), '--kill-on-invalid-dep=yes']
        job_id = int(subprocess.check_output(
            cmd + [str(script), *map(str, extra)],
            env=dict(env, UVIP_GPUS=str(gpus)), text=True).strip().split(';')[0])
        registry['jobs'].append({'name': name, 'job_id': job_id, 'gpus': gpus,
                                'formal': formal, 'dependencies': list(dependencies)})
        temporary = registry_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(registry, indent=2) + '\n')
        temporary.replace(registry_path)
        print(name, job_id, flush=True)
        return job_id

    smoke = submit('uvip_lst_smoke', scripts / 'pretrained_smoke.sbatch', gpus=4, formal=False)
    for recipe in recipes:
        name = recipe.stem
        labels = submit(name + '_labels', scripts / 'stage.sbatch', gpus=1, formal=True,
                        dependencies=[smoke], extra=[recipe, 'labels'])
        submit(name + '_stage2', scripts / 'stage.sbatch', gpus=4, formal=True,
               dependencies=[labels], extra=[recipe, 'student'])


if __name__ == '__main__':
    main()
