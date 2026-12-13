#!/bin/bash
# Sequential LAGPeR ablations for improving ViSA mAP (one GPU, ~2 h each).
# Every run changes ONE thing w.r.t. configs/LAGPeR/visa.yml (baseline: logs/LAGPeR/ViSA).
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/visa_gpu/bin/python
CFG=configs/LAGPeR/visa.yml
run() {
  name=$1; shift
  out=logs/LAGPeR/abl_$name
  if [ -f $out/model_final.pth ] || grep -q "LAGPeR_G2AG" $out/done 2>/dev/null; then echo "skip $name"; return; fi
  mkdir -p $out
  echo "[$(date '+%F %T')] start $name: $*"
  $PY tools/train_net.py --config-file $CFG OUTPUT_DIR $out "$@" > $out/stdout.log 2>&1
  echo "[$(date '+%F %T')] end $name (exit $?)"
  grep -h "^| LAGPeR_" $out/*_grpahTopk*.txt | tail -3 | tee $out/done
}
run lb1e-3      MODEL.LOSSES.LB_LAMBDA 0.001
run paper_hp    SOLVER.IMS_PER_BATCH 256 MODEL.BACKBONE.TOP_K 2 MODEL.BACKBONE.PROMPT_LEN 16
run sep_gcn     MODEL.BACKBONE.SEPARATE_VIEW_GCN True
run pq_topk     MODEL.BACKBONE.GCN_PER_QUERY_TOPK True
run gcn_grad    MODEL.BACKBONE.GCN_GRAD True
echo "[$(date '+%F %T')] all done"
# combination of the winners (paper hyper-params + per-query top-k)
run combo_hp_pq SOLVER.IMS_PER_BATCH 256 MODEL.BACKBONE.TOP_K 2 MODEL.BACKBONE.PROMPT_LEN 16 MODEL.BACKBONE.GCN_PER_QUERY_TOPK True
