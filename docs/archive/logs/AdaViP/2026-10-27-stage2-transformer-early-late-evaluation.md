# Transformer early/late checkpoint evaluation

- User requested Transformer epochs1,10,600 from the existing ModelScope
  repository; retain the preceding n50 x3 evaluation-seed protocol, nine tasks,
  max500steps,EMA/full-input,T=2,action8,horizon16,100DDPMsteps. No MLP runs.
- Direct API lookup with proxies disabled confirms new Transformer1/10/400/500
  at revision`22fd6734c7b45b0b61630964c1d7bb3dd33c7912`; no epoch600 exists
  anywhere under the requested prefix. Asked whether500was intended or600will
  be uploaded. Continue independent1/10work; never substitute500silently.
- GPU preflight:RTX3090 x8,24576MiB/card. GPUs0-5occupied by unrelated
  processes(~21565-21822MiB,43-94%utilization),6/7idle2MiB/0%. Start on6/7;
  coordinator may use other previously approved cards only after sufficient
  memory is available. One process/GPU; unrelated jobs untouched.
- Root disk14.19GiBfree; the two requested available files need7,538,794,642
  bytes. Download directly to project checkpoints,unsetting all proxies and
  using curl`--noproxy '*'`; pin revision and check exact size/SHA256 before
  atomic rename. Release manifest and API listing retained.
- Persistent runroot:
  `/data/wangzihao/outputs/manifeel/eval/stage2_transformer_early_late_n50_3seeds_steps500_20261027/`.
  Reuse prior frozen source/embedding and tested coordinator. Initial plan has
 54jobs/2700rollouts(E1/E10only); third model awaits missing-checkpoint reply.
  All jobs compare initial actor/DOF/body/task states and every sensor hash
  against stored TransformerE50 for the matching task/seed before first action.
  Seedpairs(environment/policy):(100000,42),(200000,43),(300000,44).
- E1download SHA256`38517a484f59a09c2f71d5803b42a53baa74665cc2bdf5eafe5fac5f4e7ad815`
  verified. Strict CPU savedEMA/Normalizer restore succeeds:Transformer,
  next_epoch2,global_step2040,314041736parameters. E1onlytrainedUtility in
  stageA; fresh action DP has no optimizer updates,an intentional early control.
  Detached readiness launcher waits for all downloads/CPUchecks before GPU
  dispatch; separate download/preparation/coordinator/task logs.

- E10size/SHA256verified and strictEMA/NormalizerCPUloadpassed:next_epoch11,
  global_step20400,samecontracthash`ae9ad999523206e271e811c91bc8ac2b92a0eac81312884329026f9519dfa946`.
  CoordinatorPID51192started06:50:25UTC; E1Peg onGPU6(PID51211),E10Peg onGPU7
  (PID51235). Both n50capacity preflights and storedE50initialstate/sensor
  equality checks pass. At06:53UTC,firsttasksat192/500and176/500,noerrors.
- User confirmed600willbeuploadedlater. DetachedwatcherPID53075queriesdirect
  ModelScopeAPIevery300secondsforupto24hours. On600appearance,pinitsrevision,
  verifydownloadsize/SHA256andstrictEMAepoch601/global_step1224000CPUload.
  Waitfor54earlyjobscomplete,thenextendplanandresumecoordinatorwith54results
  preservedplus27newE600jobs,total81jobs/4050rollouts. Separate
  `epoch600_status.json`/watcherlog;stoponpriorfailure/pausewithoutoverridingit.

- User replaced600withnewlyuploadedTransformerlatest(reportedE574). Verified
  exactwatcherargvandstoppedPID53075;600statuscancelled_by_user,neveraddedto
  anactiveplan. ExistingE1/E10evaluationcontinues(PID51192);at07:02UTC2/54
  taskjobscompleted,noerrors,GPU6/7~9.4GiB/card;0-5stillunrelated~21GiBjobs.
- Latestremote`transformer/checkpoints/latest.ckpt`pinnedrevision
  `58add6712d5a6d69fa37350bda81af44eb7e0f4c`,size5025610154bytes,SHA256
  `f2a7aeb87129e96a4691701b45926da00db7d25c1182f5eadb77076f40b9cf49`.
  Direct/no-proxydownloadPID56846;preparationPID58887checksstrictEMAandactual
  epoch/step/batchcursorbeforereserving27jobs/1350rolloutsafterthe54earlyjobs.
  Finalcombinedplan81jobs/4050rollouts;matchingstoredE50initialreferences.
- Coordinatorvalidatornowacceptsexactexplicitmetadataforlatestmid-epoch
  snapshotsratherthanassumingcompletedepoch+1. ExistingcompletedE1/E10
  reportsstillvalidate;explicitmetadataacceptanceandmismatchrejectionchecked.
  Nochange to running inference code,source hashes,metrics or existing results.
  Latestreadiness/queuedstate:`latest574_status.json`;combinedpendingplan:
  `plan_with_latest574.json`afterCPUverification.

- Latestdownloadsize/SHA256verified;strictCPUEMAreloadpassed07:06UTC.Actual
  metadata:next_epoch575,global_step1170960,batch_cursor0,stageC,samecontract.
  Thus574epochsarefullycompleted;thisisnotapartial574snapshot.Reservedall27
  latestjobsin`plan_with_latest574.json`;validated81uniquejobs/4050rollouts,
  onlyTransformer1/10/574,no600,andunchangedfrozeninferencesourcehashes.
  `latest574_status.json`isverified_queued_after_early_checkpoints;readiness
  process58887waitsfortheearlyqueuewithoutinterruptingactiveGPU6/7rollouts.

- User reduced this E1/E10/E574 batch to one evaluation seed per checkpoint.
  Preserve seed0(environment100000/policy42),n50,max500steps,EMAandallnine
  tasks. Total27jobs/1350rollouts(9jobs/450percheckpoint),not81/4050.
  Stopped only our dispatcher51192and latest-waiter58887; two active PowerPlug
  evaluations onGPU6/7continueuntouched. Four completed task results retained.
  Resumehelper`resume_single_seed.py`waitsforin-flighttasks,validates/adopts
  their existing reports,and resumes the27jobplanwithoutduplicaterollouts.
  Archived previousplans/statusbeforeedit. Single-seed aggregation test passes,
  meanreportedwithoutinventedSD;alljobs use onlyseed0andnoE600/MLP.

- Results-summary check: coordinator status records completion at
  2026-10-27T10:47:31UTC,27/27 jobs and1350/1350rollouts,no failures.
  Saved `results.md` reports nine-task official macro means E1=6.44%,
  E10=26.00%,E574=41.11%,all n50/single evaluation seed. E1 is the
  utility-only phase control with an untrained action DP. Matching seed0
  from the preceding n50 run gives E50=41.11%,E200=43.56%; the new late
  checkpoint does not improve the observed macro over these checkpoints.
  This check reads saved coordinator/results artifacts; it is not a new
  independent raw-trajectory audit or additional evaluation.
