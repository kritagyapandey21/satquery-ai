#!/bin/bash
# SatQuery Qwen2-VL LoRA pipeline (Colab). Logs to /content/work/run.log
set -x
# Colab's preinstalled torchao is too old for transformers>=5 and is not needed.
pip uninstall -y -q torchao
# If Google Drive is mounted (from google.colab import drive; drive.mount('/content/drive')),
# results are copied there as soon as they exist, so a reclaimed runtime loses nothing.
SAVE=/content/drive/MyDrive/satquery_qwen
save() { [ -d /content/drive/MyDrive ] && mkdir -p $SAVE && cp -r "$@" $SAVE/ ; true; }
REPO=/content/satquery; Q=$REPO/training/qwen; W=/content/work
mkdir -p $W/eval
cd $Q
step() { echo "=== STEP $1 $(date) ==="; }
step subset
[ -f $W/ben_subset/subset.parquet ] || python build_subset.py --parquet "$(python -c "from huggingface_hub import hf_hub_download as d; print(d('BIFOLD-BigEarthNetv2-0/BigEarthNet.txt','BigEarthNet.txt.parquet',repo_type='dataset',local_dir='$W/ben_txt'))")" --out $W/ben_subset || exit 1
step extract_s2
python extract_patches.py --patches $W/ben_subset/patches.csv --sensor s2 --out $W/images || exit 1
step extract_s1
# The S1 stream can drop mid-archive; retry once (already-written patches are skipped).
python extract_patches.py --patches $W/ben_subset/patches.csv --sensor s1 --out $W/images || exit 1
python extract_patches.py --patches $W/ben_subset/patches.csv --sensor s1 --out $W/images || true
step jsonl
python make_jsonl.py --subset $W/ben_subset/subset.parquet --images $W/images --out $W/jsonl || exit 1
evalset() { # tag adapter
  A=""; [ -n "$2" ] && A="--adapter $2"
  python eval_bench.py --data $W/jsonl/bench.jsonl --types binary,mcq --limit ${VQA_LIMIT:-2000} --tag $1_vqa --out $W/eval $A --batch-size 16
  python eval_bench.py --data $W/jsonl/bench.jsonl --types captioning --limit ${CAP_LIMIT:-200} --tag $1_caption --out $W/eval $A --batch-size 16
  python eval_bench.py --data $W/jsonl/bench.jsonl --types "bounding box" --limit ${BOX_LIMIT:-300} --tag $1_box --out $W/eval $A --batch-size 16
}
step pilot
[ -f $W/pilot/final/training_info.json ] || python train_lora.py --train $W/jsonl/train.jsonl --out $W/pilot --max-steps 30 --max-val-samples 0 || exit 1
SPS=$(python -c "import json;print(json.load(open('$W/pilot/final/training_info.json'))['seconds_per_step'])")
MAX=$(python -c "print(int(${BUDGET_HOURS:-2.5}*3600/$SPS)*16)")
echo "seconds/step=$SPS -> max_train_samples=$MAX"
step eval_untuned
[ -f $W/eval/untuned_box.json ] || evalset untuned ""
save $W/eval
step train
[ -f $W/qwen2vl-ben-lora/final/adapter_config.json ] || python train_lora.py --train $W/jsonl/train.jsonl --val $W/jsonl/val.jsonl --out $W/qwen2vl-ben-lora --max-train-samples $MAX || exit 1
save $W/qwen2vl-ben-lora/final
step eval_lora
evalset lora $W/qwen2vl-ben-lora/final
step compare
for t in vqa caption box; do python eval_bench.py --compare $W/eval/untuned_$t.json $W/eval/lora_$t.json; done
cd $W && zip -qr /content/qwen2vl-ben-lora.zip qwen2vl-ben-lora/final eval ben_subset/subset_stats.json pilot/final/training_info.json
save $W/eval /content/qwen2vl-ben-lora.zip
step DONE
