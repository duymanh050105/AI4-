#!/usr/bin/env bash
# Dừng server vLLM do serve/start_vllm.sh khởi động.
# Mẫu khớp bám đầu dòng lệnh (python … /bin/vllm serve) để không giết nhầm shell có chứa chữ "vllm serve".
PAT='^[^ ]*python[^ ]* [^ ]*/bin/vllm serve'
pkill -f "$PAT" || { echo "không có server vLLM đang chạy"; exit 0; }
for _ in $(seq 60); do pgrep -f "$PAT" >/dev/null || { echo "đã dừng"; exit 0; }; sleep 1; done
echo "chưa dừng sau 60 s, gửi SIGKILL"; pkill -9 -f "$PAT"
