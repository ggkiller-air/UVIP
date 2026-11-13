#!/usr/bin/env python3
"""Native paired rollout with sparse state capture or geometry-gated intervention."""
import argparse,importlib.util,json,os,sys
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--mechanism-mode',default='full',choices=['full','utility_mean_near','utility_mean_far','film_mean_near','film_mean_far'])
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--capture-states',action='store_true')
    opts,remaining=parser.parse_known_args();sys.argv=[sys.argv[0],*remaining]
    import isaacgym
    from adavip.manifeel import full_sensor_evaluation,paired_evaluation
    from adavip.manifeel.l1_mechanism_capture import MechanismProbe
    spec=importlib.util.spec_from_file_location('native',Path(__file__).with_name('eval_full_sensor_checkpoint.py'))
    evaluator=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluator)
    args=evaluator.parse_args()
    if not args.task_id or not args.paired_audit: raise ValueError('Require single task, paired audit')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    original_loader=full_sensor_evaluation.load_evaluation_policy
    original_recorder=paired_evaluation.PairedRolloutRecorder
    holders=[];probes=[]
    class Recorder(original_recorder):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw);holders.append(self)
    paired_evaluation.PairedRolloutRecorder=Recorder
    def loader(*a,**kw):
        policy,cfg,metadata=original_loader(*a,**kw)
        probes.append(MechanismProbe(policy,opts.mechanism_mode,opts.calibration,args.task_id,args.output_dir,holders,opts.capture_states))
        return policy,cfg,metadata
    full_sensor_evaluation.load_evaluation_policy=loader
    evaluator.evaluate_task(args)
    report=probes[0].save(args.output_dir)
    (args.output_dir/'MECHANISM_COMPLETE.json').write_text(json.dumps(report,indent=2)+'\n')
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
if __name__=='__main__': main()
