#!/bin/bash
# Chạy lại 8 bộ test trên hệ thống hiện tại (15/12). Kết quả: eval/run_1215/
cd /home/ekai-2/Documents/AI/ai4i_agent
export INFER_BACKEND=vllm
O=eval/run_1215
P=.venv/bin/python
$P eval/run_multi.py --raw --file eval/btc_sample.jsonl --out $O/btc_sample_result.jsonl > $O/btc_sample.log 2>&1
$P eval/run_multi.py --raw --file eval/dev_btc100.jsonl --out $O/btc100_result.jsonl > $O/btc100.log 2>&1
$P eval/run_multi.py --file eval/dev_holdout.jsonl --out $O/holdout_result.jsonl > $O/holdout.log 2>&1
$P eval/run_multi.py --file eval/dev_multi.jsonl --out $O/multi_result.jsonl > $O/multi.log 2>&1
$P eval/run_multi.py --file eval/dev_multi_v2.jsonl --out $O/multi_v2_result.jsonl > $O/multi_v2.log 2>&1
$P eval/run_multi.py --file eval/dev_calc50.jsonl --out $O/calc50_result.jsonl > $O/calc50.log 2>&1
$P eval/run_cov.py eval/dev_cov100.jsonl $O/cov100_result.jsonl > $O/cov100.log 2>&1
$P eval/report.py --out $O/REPORT.md > $O/report.log 2>&1
echo ALL_DONE
