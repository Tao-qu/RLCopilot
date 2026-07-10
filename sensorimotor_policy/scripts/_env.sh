#!/bin/bash

# Isaac Gym's native bindings link against libpython from the active Python env.
# Conda does not always expose that directory to the dynamic linker.
if [ -n "${CONDA_PREFIX:-}" ]; then
    PYTHON_ENV_PREFIX="${CONDA_PREFIX}"
elif command -v python >/dev/null 2>&1; then
    PYTHON_ENV_PREFIX="$(python -c 'import sys; print(sys.prefix)' 2>/dev/null || true)"
else
    PYTHON_ENV_PREFIX=""
fi

if [ -n "${PYTHON_ENV_PREFIX}" ] && [ -d "${PYTHON_ENV_PREFIX}/lib" ]; then
    case ":${LD_LIBRARY_PATH:-}:" in
        *":${PYTHON_ENV_PREFIX}/lib:"*) ;;
        *) export LD_LIBRARY_PATH="${PYTHON_ENV_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
    esac
fi

unset PYTHON_ENV_PREFIX
