# shellcheck shell=bash
# Sourced, not run: by the launchers of examples/pear_go. The checks before a launch, and the Ray cluster a launch
# starts on its machines and stops when it ends.

# resolved: every machine of a run reads the repository at its resolved path
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
# the run's processes: the port of the head's Ray when other machines join it, and the machine's own disk, for Ray and
# for the caches of what is compiled
PORT=${PORT:-6379}
export LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}
GPU_MEMORY_MIB=170000 # what a B200 has at least, of its 180 GB
# a socket's path must stay under 107 characters: Ray's are LOCAL_DIR/ray_<process id>/session_<...>/sockets/<name>
MAX_LOCAL_DIR_LENGTH=31
# what the launch started on this machine, as process ids, and its Ray's log
RAY_PID=
DRIVER_PID=
MEMORY_LOG_PID=
RAY_LOG=

fail() {
  echo "error: $*" >&2
  exit 1
}

warn() {
  echo "warning: $*" >&2
}

# The config file $1 names: a path, or the name of a file of examples/pear_go/configs.
find_config() {
  local configs=$ROOT/examples/pear_go/configs

  if [ -f "$1" ]; then
    realpath "$1"
  elif [ -f "$configs/${1%.sh}.sh" ]; then
    echo "$configs/${1%.sh}.sh"
  else
    fail "${1:+no config $1: }name one of"$'\n'"$(cd "$configs" && printf '  %s\n' *.sh | sed 's/\.sh$//')"
  fi
}

# Ends the launch unless the path $1 exists; $2 says how to make it.
require_path() {
  if [ ! -e "$1" ]; then
    fail "$1 is missing: $2"
  fi
}

# The work directory with its training environment and the directories of $1...: names under $WORK_DIR/envs.
check_installation() {
  local name

  if [ -z "${WORK_DIR:-}" ]; then
    fail "set WORK_DIR to the directory scripts/install.sh built: export WORK_DIR=<work dir>"
  fi
  export WORK_DIR
  export VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
  for name in verl "$@"; do
    require_path "$WORK_DIR/envs/$name" "WORK_DIR=$WORK_DIR bash scripts/install.sh $name"
  done
}

# This machine: $1 GPUs at least, B200s unless GPU names another, and a disk of its own that programs run from. Less
# host memory than $2 GB is only a warning.
check_machine() {
  local gpu_n memory_mib host_gb probe

  gpu_n=$(nvidia-smi -L 2> /dev/null | grep -c '^GPU ' || true)
  if [ "$gpu_n" -lt "$1" ]; then
    fail "$(hostname) has $gpu_n GPUs, the launch needs $1"
  fi
  memory_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -n 1)
  if [ "$GPU" = b200 ] && [ "$memory_mib" -lt "$GPU_MEMORY_MIB" ]; then
    fail "the GPUs of $(hostname) have $((memory_mib / 1024)) GiB: these settings are for B200s of 180 GB"
  fi
  host_gb=$(free -g | awk '/^Mem:/ {print $2}')
  if [ "$host_gb" -lt "$2" ]; then
    warn "$(hostname) has $host_gb GB of host memory, these settings ran on machines with 1 TB (docs/training.md)"
  fi

  if [ "${#LOCAL_DIR}" -gt "$MAX_LOCAL_DIR_LENGTH" ]; then
    fail "LOCAL_DIR ($LOCAL_DIR) is too long for the paths of Ray's sockets: set one of at most $MAX_LOCAL_DIR_LENGTH" \
      "characters"
  fi
  # shellcheck disable=SC2174  # the mode is for the directory named, not for the parents -p makes
  mkdir -p -m 700 "$LOCAL_DIR"
  probe=$(mktemp "$LOCAL_DIR/probe.XXXXXX")
  printf '#!/bin/sh\n' > "$probe"
  chmod +x "$probe"
  if ! "$probe" 2> /dev/null; then
    rm -f "$probe"
    fail "no program runs from $LOCAL_DIR (its file system is mounted noexec): set LOCAL_DIR to a directory of" \
      "another local disk"
  fi
  rm -f "$probe"
}

# Writes this machine's host memory to the file $1 every 5 minutes, in the background: its peak, sampled every 30 s, and
# the programs that hold the most. When Ray ends a run's process for the machine's memory, it shows which took it.
start_memory_log() {
  local used_gb peak_gb

  # until the launcher is gone, also when it was killed without its traps
  while kill -0 $$ 2> /dev/null; do
    peak_gb=0
    for _ in $(seq 10); do
      sleep 30
      used_gb=$(free -g | awk '/^Mem:/ {print $3}')
      peak_gb=$((used_gb > peak_gb ? used_gb : peak_gb))
    done
    echo "$(date '+%F %T') peak $peak_gb GB of $(free -g | awk '/^Mem:/ {print $2}') GB: $(
      ps -u "$(id -un)" -o rss=,comm= |
        awk '{gb[$2] += $1 / 1048576} END {for (name in gb) printf "%.0f GB %s\n", gb[name], name}' |
        sort -rn | head -n 6 | paste -sd ,
    )"
  done >> "$1" 2> /dev/null &
  MEMORY_LOG_PID=$!
}

# A free port of this machine.
free_port() {
  "$VERL_ENV/bin/python" -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])'
}

# The address other machines reach this one at: NODE_IP, or the one Ray finds.
node_ip() {
  if [ -n "${NODE_IP:-}" ]; then
    echo "$NODE_IP"
  else
    "$VERL_ENV/bin/python" -c 'import ray.util; print(ray.util.get_node_ip_address())'
  fi
}

# The amount of the Ray resource $1 the cluster at RAY_ADDRESS has.
cluster_resource() {
  "$VERL_ENV/bin/ray" status --address "$RAY_ADDRESS" 2> /dev/null |
    awk -v name="$1" '$2 == name {split($1, n, "/"); printf "%d", n[2]}'
}

is_cluster_up() {
  "$VERL_ENV/bin/ray" status --address "$RAY_ADDRESS" > /dev/null 2>&1
}

# Starts Ray on this machine in the background, as the role $1 of scripts/start_ray_node.sh, with its log and the memory
# log in the directory $2 and, to join a cluster, the head's address as $3. stop_all ends it with the launch.
start_ray() {
  local role=$1 log_dir=$2 head_address=${3:-}

  export RAY_TMPDIR=$LOCAL_DIR/ray_$$
  trap stop_all EXIT
  trap 'exit 130' INT TERM HUP
  start_memory_log "$log_dir/memory_$(hostname -s).log"
  RAY_LOG=$log_dir/ray_$(hostname -s).log
  # more CPU slots than cores, as most of Ray's processes idle
  PORT=$PORT NUM_CPUS=${NUM_CPUS:-$(($(nproc) * 4))} \
    setsid bash "$ROOT/scripts/start_ray_node.sh" "$role" ${head_address:+"$head_address"} > "$RAY_LOG" 2>&1 &
  RAY_PID=$!
}

# Runs the command $@ until it ends, or until a signal ends the launch, and returns its status.
run_driver() {
  local status=0

  # in a process group of its own, which stop_all ends; in the background, as a trap runs only between the commands
  setsid "$@" &
  DRIVER_PID=$!
  wait "$DRIVER_PID" || status=$?
  return "$status"
}

# Ends what the launch started on this machine.
# shellcheck disable=SC2329  # it runs from start_ray's trap
stop_all() {
  trap - EXIT
  if [ -n "$DRIVER_PID" ]; then
    kill -- "-$DRIVER_PID" 2> /dev/null || true
  fi
  kill "$RAY_PID" ${MEMORY_LOG_PID:+"$MEMORY_LOG_PID"} 2> /dev/null || true
  wait "$RAY_PID" 2> /dev/null || true
  # what Ray's own stop left behind, by the directory in its command line
  pkill -u "$(id -u)" -f "$RAY_TMPDIR/" 2> /dev/null || true
  rm -rf "$RAY_TMPDIR"
}

# Waits until the Ray this machine started answers.
wait_for_ray() {
  until is_cluster_up; do
    if ! kill -0 "$RAY_PID" 2> /dev/null; then
      tail -n 20 "$RAY_LOG" >&2
      fail "Ray did not start on $(hostname), its log: $RAY_LOG"
    fi
    sleep 2
  done
}

# Waits until the cluster has $1 of the Ray resource $2, as the other machines join it.
wait_for_machines() {
  local resource_n

  until resource_n=$(cluster_resource "$2") && [ "${resource_n:-0}" -ge "$1" ]; do
    if ! kill -0 "$RAY_PID" 2> /dev/null; then
      fail "Ray ended while waiting for the other machines"
    fi
    sleep 5
  done
}

# Joins this machine to the cluster of the head $1 (<ip> or <ip>:<port>) as the role $2, with its logs in the directory
# $3, and stays until that cluster ends.
join_cluster() {
  local head_address=$1

  if [[ "$head_address" != *:* ]]; then
    head_address=$head_address:$PORT
  fi
  export RAY_ADDRESS=$head_address
  echo "waiting for the first machine's Ray at $head_address"
  until is_cluster_up; do
    sleep 5
  done
  start_ray "$2" "$3" "$head_address"
  echo "$(hostname) joins as a $2 machine, its log: $RAY_LOG"
  wait "$RAY_PID" || true
  if is_cluster_up; then
    tail -n 20 "$RAY_LOG" >&2
    fail "Ray ended on $(hostname) while the run goes on"
  fi
  echo "the run at $head_address has ended"
}
