#!/bin/bash
# Shared helpers sourced by every experiment script.

# Activate environment if PE_ENV is set (e.g. export PE_ENV=pe_env in ~/.bashrc)
if [[ -n "${PE_ENV:-}" ]]; then
  # Try conda first, then virtualenv
  if command -v conda &>/dev/null; then
    conda activate "$PE_ENV" 2>/dev/null || true
  elif [[ -f "$PE_ENV/bin/activate" ]]; then
    source "$PE_ENV/bin/activate"
  fi
fi

mkdir -p logs results figures

# Wait for a list of background PIDs and exit non-zero if any failed.
wait_pids() {
  local failed=0
  for pid in "$@"; do
    if ! wait "$pid"; then
      echo "ERROR: process $pid failed" >&2
      failed=1
    fi
  done
  [[ $failed -eq 0 ]]
}
