#!/bin/sh
# Detail-stage experiments on a copy of a job's fit: name smoothness detail_kw-json ...
# usage: sh exp_detail.sh <job dir> <height>   (run from scripts/)
JOB=$1; H=$2; OUT=../out/exp_detail
run() {
  mkdir -p $OUT/$1
  cp $JOB/fit/coarse.npz $JOB/fit/params.npz $JOB/fit/scanprep_*.npz $OUT/$1/
  ../.venv/Scripts/python.exe -W ignore fit_scan.py $JOB/scan.glb --out $OUT/$1 --height $H --detail_only \
    --smoothness $2 --detail_kw "$3" 2>&1 | grep -i "model->scan\|Traceback\|Error" | sed "s/^/$1: /"
}
run s01 0.1 '{}'
run s03r20 0.3 '{"rounds": 20}'
run s03near 0.3 '{"match_near": 0.03}'
run s03all 0.3 '{"rounds": 20, "match_near": 0.03, "match_far": 0.06}'
