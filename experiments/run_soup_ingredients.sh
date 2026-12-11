#!/bin/bash
# Round 3: train diverse "soup ingredients" (same arch + same pretrained init, different seed / recipe).
# Their weights are later averaged by experiments/make_soup.py (uniform model soup).
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/visa_gpu/bin/python
LBASE="SOLVER.IMS_PER_BATCH 256 MODEL.BACKBONE.TOP_K 2 MODEL.BACKBONE.PROMPT_LEN 16"   # paper hp for LAGPeR
run() {   # run <dataset> <name> <args...>
  ds=$1; name=$2; shift 2
  out=logs/$ds/soup_$name
  if grep -q "|" $out/done 2>/dev/null; then echo "skip $ds/$name"; return; fi
  mkdir -p $out
  extra=""; [ "$ds" = LAGPeR ] && extra="$LBASE"
  echo "[$(date '+%F %T')] start $ds/$name: $*"
  $PY tools/train_net.py --config-file configs/$ds/visa.yml OUTPUT_DIR $out $extra "$@" > $out/stdout.log 2>&1
  echo "[$(date '+%F %T')] end $ds/$name (exit $?)"
  grep -h "^| " $out/*_grpahTopk*.txt | grep -v "Dataset\|:---" | tail -4 | tee $out/done
}
run CARGO  ni8    DATALOADER.NUM_INSTANCE 8
run LAGPeR s1     SEED 1
run CARGO  ls01   MODEL.LOSSES.CE.EPSILON 0.1
run LAGPeR s2_ni4 SEED 2 DATALOADER.NUM_INSTANCE 4
run CARGO  s1     SEED 1
run LAGPeR s3_ls  SEED 3 MODEL.LOSSES.CE.EPSILON 0.1
run CARGO  s2_ls  SEED 2 MODEL.LOSSES.CE.EPSILON 0.1
run LAGPeR s4_ni4 SEED 4 DATALOADER.NUM_INSTANCE 4
echo "[$(date '+%F %T')] all done"
