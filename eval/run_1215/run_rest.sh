#!/bin/bash
# Chạy nốt 3 bộ còn lại sau khi máy khởi động lại (calc50, cov100, bộ gốc 182 câu).
cd /home/ekai-2/Documents/AI/ai4i_agent
export INFER_BACKEND=vllm
O=eval/run_1215
P=.venv/bin/python
until curl -s -m 3 127.0.0.1:8000/v1/models | grep -q qwen; do sleep 5; done
echo VLLM_READY
$P eval/run_multi.py --file eval/dev_calc50.jsonl --out $O/calc50_result.jsonl > $O/calc50.log 2>&1
$P eval/run_cov.py eval/dev_cov100.jsonl $O/cov100_result.jsonl > $O/cov100.log 2>&1
$P eval/report.py --out $O/REPORT.md > $O/report.log 2>&1
echo ALL_DONE
