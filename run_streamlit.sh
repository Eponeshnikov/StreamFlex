#!/usr/bin/env bash
#
# Запускает Streamlit внутри tmux и подключается в интерактивном терминале.
# Сервер продолжает работать, даже если терминал/VSCode-таск закрыт;
# при повторном запуске просто переподключается к уже живой сессии.
#
# Использование:
#   ./run_streamlit.sh                 # запустить (или переподключиться)
#   STREAMFLEX_TMUX_SESSION=foo ./run_streamlit.sh   # своё имя сессии
#   STREAMFLEX_MEM_MAX=100G ./run_streamlit.sh       # свой лимит памяти
#   STREAMFLEX_LAN_ADDRESS=... ./run_streamlit.sh    # свой адрес, пусто — loopback
#
# Streamlit запускается внутри cgroup-scope с жёстким лимитом памяти и
# без свопа (MemorySwapMax=0): при превышении ядро мгновенно убивает ТОЛЬКО
# этот процесс, не давая системе уйти в zram-своп и зависнуть целиком.

set -euo pipefail

SESSION="${STREAMFLEX_TMUX_SESSION:-streamflex}"
MEM_MAX="${STREAMFLEX_MEM_MAX:-100G}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

LAN_ARGS=()
if [[ -v STREAMFLEX_LAN_ADDRESS ]]; then
    LAN_ARGS=("${STREAMFLEX_LAN_ADDRESS:-127.0.0.1}")
elif [[ -n "$(ip -4 -o addr show to 192.168.11.167/32 2>/dev/null || true)" ]]; then
    LAN_ARGS=("192.168.11.167")
fi

# Dr.Jit (Mitsuba/Sionna) ищет неверсионный libLLVM.so и пути Debian, которых
# на Fedora нет, поэтому LLVM-бэкенд падает с
# "jitc_llvm_init(): LLVM API initialization failed". Указываем самую свежую
# версионную библиотеку явно (см. DRJIT_LIBLLVM_PATH).
if [[ -z "${DRJIT_LIBLLVM_PATH:-}" ]]; then
    _llvm="$(ls -1 /usr/lib64/libLLVM.so.* /lib64/libLLVM.so.* 2>/dev/null \
        | sort -V | tail -1 || true)"
    [[ -n "${_llvm:-}" ]] && export DRJIT_LIBLLVM_PATH="$_llvm"
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux-сессия '$SESSION' уже запущена — подключаюсь..."
elif [[ ! -v STREAMFLEX_TMUX_SESSION && ! -v STREAMFLEX_MEM_MAX && ! -v STREAMFLEX_LAN_ADDRESS ]] &&
    systemctl --user is-active --quiet kai-streamflex.service; then
    echo "StreamFlex уже запущен через kai-streamflex.service."
    exit 0
else
    # Streamlit sizes ./static on start-up and over 1 GB switches static serving
    # off (three.js with it). The 3D mesh cache static/scene3d is pruned while
    # the app runs, but can still be over at a restart: drop its oldest files.
    if [[ -d "$ROOT/static/scene3d" ]]; then
        find "$ROOT/static/scene3d" -maxdepth 1 -name '*.bin' -printf '%T@ %s %p\n' \
            | sort -rn | awk -v cap=$((640 * 1024 * 1024)) '{t += $2; if (t > cap) print $3}' \
            | xargs -r rm -f --
    fi
    COMMAND=("$ROOT/.venv/bin/python" "$ROOT/streamflex_server.py"
        "${LAN_ARGS[@]}" --server.enableAgentApi=true)
    printf -v launch '%q ' env "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR" \
        "DRJIT_LIBLLVM_PATH=${DRJIT_LIBLLVM_PATH:-}" "VIRTUAL_ENV=$ROOT/.venv" \
        "PATH=$ROOT/.venv/bin:$PATH" systemd-run --user --scope --collect \
        -p "MemoryMax=$MEM_MAX" -p MemorySwapMax=0 "${COMMAND[@]}"
    tmux new-session -d -s "$SESSION" -c "$ROOT" "exec $launch"
    echo "Streamlit запущен в tmux-сессии '$SESSION' (лимит памяти $MEM_MAX, без свопа)."
fi

if [[ -t 0 && -t 1 && "${TERM:-dumb}" != dumb ]]; then
    exec tmux attach -t "$SESSION"
fi
