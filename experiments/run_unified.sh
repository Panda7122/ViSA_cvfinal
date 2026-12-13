#!/bin/bash
# Unified recipe: LAGPeR trained with exactly the CARGO config (configs/CARGO/visa.yml hyper-params),
# evaluated only at the last epoch (no test-set checkpoint selection), then flip + AQE at test time.
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/visa_gpu/bin/python
U="SOLVER.IMS_PER_BATCH 256 MODEL.BACKBONE.TOP_K 2 MODEL.BACKBONE.PROMPT_LEN 16 DATALOADER.NUM_INSTANCE 4 TEST.EVAL_PERIOD 120"
for spec in "unified:MODEL.BACKBONE.STRIDE_SIZE (12,12)" "unified_s1210:MODEL.BACKBONE.STRIDE_SIZE (12,10)"; do
  name=${spec%%:*}; args=${spec#*:}; out=logs/LAGPeR/$name; mkdir -p $out
  echo "[$(date '+%F %T')] start $name: $args"
  $PY tools/train_net.py --config-file configs/LAGPeR/visa.yml OUTPUT_DIR $out $U $args > $out/stdout.log 2>&1
  echo "[$(date '+%F %T')] end $name (exit $?)"
  echo "-- $name + flip + AQE"
  $PY tools/train_net.py --config-file $out/config.yaml --eval-only MODEL.WEIGHTS $out/model_best.pth OUTPUT_DIR $out/eval_flip_aqe \
      TEST.FLIP.ENABLED True TEST.AQE.ENABLED True 2>&1 | grep -E "^\| LAGPeR"
done
echo "[$(date '+%F %T')] all done"
