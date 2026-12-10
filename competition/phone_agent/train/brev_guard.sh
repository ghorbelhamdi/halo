#!/bin/bash
# Watches one run of train/brev_qwen.sh on a Brev instance from the PC (WSL), fetches its results and DELETES
# the instance. It needs nobody: start it detached from any terminal (see the end of this file).
#
#   bash brev_guard.sh NAME RUN PRICE_PER_HOUR CREATED_EPOCH [DEST]
#
# NAME = the Brev instance (also its host name in brev's ssh config), RUN = the run's name on it,
# CREATED_EPOCH = `date +%s` of the instance's creation, DEST = where the results go (default
# ~/halo-run/qwen2b-v7). Every POLL seconds it reads over ssh: the exit file, docker's state of the container,
# the size of the log.
#
# It deletes the instance in ONE case only: the run has written its exit file (Q/out/RUN.exit). Then it copies
# the results to DEST (logs, exit file, checkpoints or FETCH_PATHS, `docker logs`, what PRE_FETCH gathers),
# compares every file's SHA-256 with the instance's, runs `brev delete NAME` and waits until `brev ls` no
# longer lists it. If the copy cannot be verified in COPY_TRIES tries, nothing is deleted (see below).
#
# Whenever a run only LOOKS dead it deletes nothing. It writes what it saw to DEST/guard/suspect.txt (docker ps
# and the container's state as read, the last log lines, docker's and the servers' logs, brev ls), copies what
# can be copied, writes a line with "WATCH ENDED" to the log and stops: whoever watches the log then looks and
# decides (delete, start the run again on the same machine, or start this watch again). The cases:
#   (b) docker says twice in a row that the container has stopped, and there is no exit file,
#   (c) the log has not grown for STALL seconds,
#   (d) the instance has not answered over ssh for UNREACHABLE seconds,
#   (e) the results could not be copied and verified.
# So DEST/guard/guard.log has to be watched for "WATCH ENDED" and "GUARD DONE". There is no cost or time limit.
# Why (b) to (d) delete nothing: a failed read of docker's state looks the same as a stopped container, and a
# machine deleted on that reading takes a live run with it.
# FETCH_PATHS (folders under Q on the instance, for example "out") replaces the list of what is copied; RQ is Q
# relative to the instance's home (default qwen). Log: DEST/guard/guard.log (one line per poll);
# DEST/guard/guard.state = the last line.
set -u
NAME=$1; RUN=$2; PRICE=$3; CREATED=$4; DEST=${5:-$HOME/halo-run/qwen2b-v7}
POLL=${POLL:-120}; STALL=${STALL:-1800}; UNREACHABLE=${UNREACHABLE:-900}; COPY_TRIES=${COPY_TRIES:-5}; RQ=${RQ:-qwen}
export PATH="$HOME/.local/bin:$PATH"
G=$DEST/guard; mkdir -p "$G" "$DEST/$RUN"
LOG=$G/guard.log
# SSH_CONFIG: an ssh config file of your own with the host NAME (a copy of brev's entry: `brev refresh` drops
# the entry of an instance that Brev lists as failed although the machine runs).
SSH="ssh ${SSH_CONFIG:+-F $SSH_CONFIG} -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=accept-new"
say() { echo "$(date '+%F %T %Z') $*" | tee -a "$LOG" > "$G/guard.state"; }
cost() { awk -v s="$(( $(date +%s) - CREATED ))" -v p="$PRICE" 'BEGIN { printf "%.2f", s / 3600 * p }'; }

fetch() {   # copies and verifies; 0 when every file on the PC has the instance's SHA-256
  local list
  # what the container itself printed, and whatever PRE_FETCH gathers (a shell command run in Q on the instance,
  # for example copying a server's log out of a work folder), into Q/guard-collect: copied with the rest
  $SSH -n "$NAME" "cd $RQ && mkdir -p guard-collect && { docker logs $RUN > guard-collect/$RUN.docker.log 2>&1 || sudo -n docker logs $RUN > guard-collect/$RUN.docker.log 2>&1; ${PRE_FETCH:-true}; } ; true" || true
  if [ -n "${FETCH_PATHS:-}" ]; then
    list=$($SSH -n "$NAME" "cd $RQ && find $FETCH_PATHS guard-collect -type f | sort -u") || return 1
  else
  list=$($SSH -n "$NAME" "cd $RQ && { ls out/$RUN.exit out/$RUN.started out/logs/$RUN.* 2>/dev/null; \
      if ls out/checkpoints/$RUN/checkpoint-*/model.safetensors >/dev/null 2>&1; then find out/checkpoints/$RUN -type f; \
      else find work/$RUN/checkpoints/$RUN -type f -path '*checkpoint-*' ! -name '*.pt' ! -name '*.bin' 2>/dev/null; fi; \
      find work/$RUN/checkpoints/$RUN/log guard-collect -type f 2>/dev/null; } | sort -u") || return 1
  fi
  [ -n "$list" ] || { say "fetch: nothing to copy on the instance"; return 0; }
  echo "$list" > "$G/files.txt"
  $SSH "$NAME" "cd $RQ && tar cf - -T -" < "$G/files.txt" | tar xf - -C "$DEST/$RUN" || return 1
  $SSH "$NAME" "cd $RQ && xargs -d '\n' sha256sum" < "$G/files.txt" > "$G/remote.sha256" || return 1
  ( cd "$DEST/$RUN" && sha256sum -c "$G/remote.sha256" ) > "$G/verify.txt" 2>&1 || { say "fetch: VERIFY FAILED (see $G/verify.txt)"; return 1; }
  say "fetch: $(wc -l < "$G/files.txt") files copied to $DEST/$RUN and verified by SHA-256 ($(du -sh "$DEST/$RUN" | cut -f1))"
  $SSH -n "$NAME" "touch $RQ/out/fetched" || true
  return 0
}

report() {  # $1 = why. Evidence to the PC; NOTHING is deleted; the watch ends
  say "SUSPECT: $1. Writing the evidence to $G/suspect.txt; nothing is deleted"
  { date '+%F %T %Z'; echo "why: $1"; echo "=== over ssh"
    $SSH -n "$NAME" "cd $RQ; echo '--- docker ps -a'; (docker ps -a 2>/dev/null || sudo -n docker ps -a) 2>&1; \
      echo '--- container state'; (docker inspect -f '{{json .State}}' $RUN 2>/dev/null || sudo -n docker inspect -f '{{json .State}}' $RUN) 2>&1; \
      echo '--- exit file'; cat out/$RUN.exit 2>&1; echo '--- gpu'; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1; \
      echo '--- processes'; ps -eo pid,etime,args | grep -E 'vllm|eval.py|lm_eval|halo|python' | grep -v grep | cut -c1-200 | head -20; \
      echo '--- last lines of the log'; tail -c 5000 out/logs/$RUN.log 2>&1 | tr '\r' '\n' | tail -40; \
      echo '--- docker logs (tail)'; (docker logs --tail 60 $RUN 2>&1 || sudo -n docker logs --tail 60 $RUN 2>&1) | tail -60; \
      for f in work/*/vllm-*.log; do [ -f \"\$f\" ] && { echo \"--- \$f (tail)\"; tail -n 80 \"\$f\"; }; done" 2>&1
    echo "=== ssh ended with $?"; echo "=== brev ls"; brev ls 2>&1; } > "$G/suspect.txt" 2>&1
  fetch || say "the copy of the results did not work (see $G/verify.txt)"
  say "WATCH ENDED without deleting anything: $1. Look at $G/suspect.txt and decide (cost so far ~\$$(cost))"
  exit 3
}

finish() {  # the run has written its exit file: copy, verify, delete
  say "ENDING: $1 (cost so far ~\$$(cost))"
  local t=0
  until fetch; do
    t=$(( t + 1 ))
    [ "$t" -lt "$COPY_TRIES" ] || report "the results could not be copied and verified in $COPY_TRIES tries"
    sleep 120
  done
  while brev ls 2>&1 | tee "$G/brev-ls.txt" | grep -qw "$NAME"; do
    say "brev delete $NAME: $(brev delete "$NAME" < /dev/null 2>&1 | tr '\n' ' ' | cut -c1-300)"
    sleep 90
    brev ls > /dev/null 2>&1 || { say "brev ls fails: trying again"; sleep 60; }
  done
  if brev ls > "$G/brev-ls.txt" 2>&1 && ! grep -qw "$NAME" "$G/brev-ls.txt"; then
    say "DELETED: brev ls no longer lists $NAME ($(tr '\n' ' ' < "$G/brev-ls.txt" | cut -c1-200)). Final cost ~\$$(cost). GUARD DONE"
  else
    say "DELETE NOT CONFIRMED: check by hand with 'brev ls' and 'brev delete $NAME'. WATCH ENDED"
  fi
  exit 0
}

[ "${TEST_FETCH:-0}" != 1 ] || { fetch; echo "fetch returned $?"; exit 0; }   # a dry test of the copy: nothing is deleted
[ "${TEST_REPORT:-0}" != 1 ] || report "a test of the report (TEST_REPORT=1)"   # deletes nothing
say "guard started for instance $NAME run $RUN (\$$PRICE/h, poll ${POLL}s; deletes only after the exit file and a verified copy; reports and stops when the run looks dead), pid $$"
last_size=-1; last_change=$(date +%s); last_contact=$(date +%s); n=0; dead=0
while true; do
  now=$(date +%s)
  out=$($SSH -n "$NAME" "cd $RQ 2>/dev/null; echo EXIT=\$(cat out/$RUN.exit 2>/dev/null); \
      r=\$(docker inspect -f '{{.State.Running}}' $RUN 2>/dev/null) || r=\$(sudo -n docker inspect -f '{{.State.Running}}' $RUN 2>/dev/null) || r=unknown; echo RUNNING=\$(echo \$r | tr -d ' \n'); \
      echo SIZE=\$(stat -c %s out/logs/$RUN.log 2>/dev/null || echo 0); \
      echo LAST=\$(tail -c 3000 out/logs/$RUN.log 2>/dev/null | tr '\r' '\n' | grep -a . | tail -1 | cut -c1-220)" 2>/dev/null)
  if [ -n "$out" ] && echo "$out" | grep -q '^SIZE='; then
    last_contact=$now
    ex=$(echo "$out" | sed -n 's/^EXIT=//p'); running=$(echo "$out" | sed -n 's/^RUNNING=//p')
    size=$(echo "$out" | sed -n 's/^SIZE=//p'); last=$(echo "$out" | sed -n 's/^LAST=//p')
    [ "$size" = "$last_size" ] || { last_size=$size; last_change=$now; }
    say "poll: exit=${ex:--} running=${running:--} log=${size}B quiet=$(( now - last_change ))s cost~\$$(cost) | $last"
    [ "${TEST_POLL:-0}" != 1 ] || { echo "TEST_POLL: exit='${ex}' running='${running}' size='${size}': nothing is deleted"; exit 0; }
    [ -z "$ex" ] || finish "the run has finished with exit code $ex"
    # Only docker's own "false" counts, and only twice in a row; an answer that could not be read is not a stop.
    if [ "$running" = false ]; then dead=$(( dead + 1 )); else dead=0; fi
    [ "$dead" -lt 2 ] || report "docker says the container has stopped and there is no exit file"
    [ $(( now - last_change )) -lt "$STALL" ] || report "the log has not grown for $(( now - last_change )) s"
  else
    say "poll: NO ANSWER from $NAME over ssh for $(( now - last_contact )) s"
    [ $(( now - last_contact )) -lt "$UNREACHABLE" ] || report "the instance has not answered over ssh for $(( now - last_contact )) s"
  fi
  n=$(( n + 1 ))
  if [ $(( n % 15 )) = 0 ]; then
    brev refresh > /dev/null 2>&1
    l=$(brev ls 2>&1) && ! echo "$l" | grep -qw "$NAME" && { say "brev ls no longer lists $NAME: $(echo "$l" | head -1). WATCH ENDED"; exit 3; }
  fi
  sleep "$POLL"
done

# Start it on the PC so that it outlives the ssh session AND keeps WSL running (a process started inside WSL
# over ssh dies with the session, and the distribution stops when its last wsl.exe ends). From PowerShell:
#   Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=
#     'wsl.exe -e bash /home/USER/halo-run/qwen2b-v7/guard/brev_guard.sh NAME RUN PRICE CREATED'}
# By hand: tail DEST/guard/guard.log ; cat DEST/guard/suspect.txt ; brev ls ; brev delete NAME
