#!/bin/bash
# Round 2: push LAGPeR mAP (no post-processing). Base = paper hyper-params (abl_paper_hp, avg mAP 27.38).
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/visa_gpu/bin/python
CFG=configs/LAGPeR/visa.yml
BASE="SOLVER.IMS_PER_BATCH 256 MODEL.BACKBONE.TOP_K 2 MODEL.BACKBONE.PROMPT_LEN 16"
run() {
  name=$1; shift
  out=logs/LAGPeR/sota_$name
  if grep -q "LAGPeR_G2AG" $out/done 2>/dev/null; then echo "skip $name"; return; fi
  mkdir -p $out
  echo "[$(date '+%F %T')] start $name: $*"
  $PY tools/train_net.py --config-file $CFG OUTPUT_DIR $out $BASE "$@" > $out/stdout.log 2>&1
  echo "[$(date '+%F %T')] end $name (exit $?)"
  grep -h "^| LAGPeR_" $out/*_grpahTopk*.txt | tail -3 | tee $out/done
}
run ls01     MODEL.LOSSES.CE.EPSILON 0.1          # label smoothing (TransReID default)
run ni4      DATALOADER.NUM_INSTANCE 4            # 64 IDs x 4 imgs per batch instead of 32 x 8
run ep160    SOLVER.MAX_EPOCH 160                 # longer schedule
run repeat   SOLVER.MAX_EPOCH 120                 # same as paper_hp: measures run-to-run noise
echo "[$(date '+%F %T')] all done"
