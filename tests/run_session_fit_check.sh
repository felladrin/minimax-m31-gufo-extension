#!/bin/sh
# Inside gufo-runtime WITH the GPU (/dev/kfd and /dev/dri, the io_uring seccomp profile, --ulimit memlock=-1:-1),
# with nothing else loaded and under a GTT guard: the session-fit claim (runner.cpp ResourceClaim).
#   1. One session loads, and the engine logs the compute buffer it allocated at load. A build without that
#      allocation stops here, before step 2: it would skip Gufo's check and try to allocate the sessions.
#   2. Gufo refuses 1000 sessions at load ("exceeds state capacity"), before allocating any.
# Usage: run_session_fit_check.sh MODEL_FIRST_SHARD [gufo serve llm options...]   (GUFO_EXTENSIONS_DIR set)
set -u
MODEL=$1; shift
W=$(mktemp -d)
start=$(date +%s)
gufo serve --host 127.0.0.1 --port 18089 llm --model "$MODEL" -j 1 "$@" > $W/one.log 2>&1 &
pid=$!
ready=0
for _ in $(seq 1800); do
  if curl -sf http://127.0.0.1:18089/ready > /dev/null 2>&1; then ready=1; break; fi
  kill -0 $pid 2> /dev/null || break
  sleep 1
done
load_s=$(( $(date +%s) - start ))
kill $pid 2> /dev/null
wait $pid 2> /dev/null
if [ $ready != 1 ] || ! grep -q 'compute buffer' $W/one.log; then
  echo "FAIL: one session did not load with its compute buffer allocated at load"
  tail -5 $W/one.log
  exit 1
fi
echo "PASS: one session loads in ${load_s} s, $(grep -o 'compute buffer [0-9.]* GiB' $W/one.log)"
# accepted, the server would keep running: give it the first load's time plus a minute to refuse
timeout $((load_s + 60)) gufo serve --host 127.0.0.1 --port 18089 llm --model "$MODEL" -j 1000 "$@" > $W/many.log 2>&1
rc=$?
if [ $rc = 124 ] || ! grep -q 'exceeds state capacity' $W/many.log; then
  echo "FAIL: 1000 sessions were not refused at load (exit $rc)"
  tail -5 $W/many.log
  exit 1
fi
echo "PASS: $(grep -o '1000 sessions at [^;]*; at most [0-9]* sessions fit' $W/many.log)"
rm -rf $W
