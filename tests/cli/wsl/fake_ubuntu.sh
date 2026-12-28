#!/bin/bash
set -eu

build_tools() {
    for tool in cc gcc g++ make; do ln -sf true "$HOME/bin/$tool"; done
}

case ${0##*/} in
fake_ubuntu.sh)
    PATH=/usr/bin:/bin
    cd "$HOME"
    mkdir -p bin .local/bin
    cp /usr/bin/{bash,cat,chmod,env,grep,head,ln,mkdir,mktemp,rm,true,uname} bin
    ln -s bash bin/sh
    cp "$0" bin/fake
    chmod +x bin/fake
    for tool in apt apt-get sudo nvidia-smi; do ln -s fake "bin/$tool"; done
    if [[ $CASE != fresh ]]; then build_tools; ln -s fake bin/curl; fi
    if [[ $CASE == reuse || $CASE == start_error ]]; then ln -s ../../bin/fake .local/bin/br; fi
    if [[ $1 == --exec || $1 == -e || $1 == -- ]]; then shift; fi
    exec bwrap --unshare-net --dev /dev --tmpfs /tmp --bind "$HOME" /home/test \
        --ro-bind /usr/lib /usr/lib --ro-bind /usr/lib64 /usr/lib64 \
        --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
        --symlink /home/test/bin /usr/bin --symlink /usr/bin /bin \
        --chdir /home/test --setenv HOME /home/test --setenv PATH /usr/bin:/home/test/.local/bin \
        -- "$@" ;;
nvidia-smi)
    [[ $CASE != gpu_error ]] || exit 9
    echo 'GPU 0: NVIDIA GeForce RTX 4070 (UUID: GPU-abc)' ;;
sudo)
    "$@" ;;
apt|apt-get)
    if [[ " $* " == *" install "* ]]; then
        echo packages >> "$HOME/actions"
        if [[ " $* " == *" build-essential "* ]]; then build_tools; fi
        if [[ " $* " == *" curl "* ]]; then ln -sf fake "$HOME/bin/curl"; fi
    fi ;;
curl)
    echo download >> "$HOME/actions"
    [[ $CASE != download_error ]] || exit 22
    [[ $* == *https://github.com/ProjectDMX/BigRabbit/releases/latest/download/install.sh* ]]
    while (( $# )); do
        if [[ $1 == -*o || $1 == --output ]]; then shift; exec > "$1"; fi
        shift
    done
    cat <<'EOF'
echo install >> "$HOME/actions"
ln -s "$HOME/bin/fake" "$HOME/.local/bin/br"
EOF
    ;;
br)
    if [[ $* == --version ]]; then echo 'BigRabbit 0.0.2'; exit; fi
    echo "br $*" >> "$HOME/actions"
    read -r choice
    if [[ $choice == model-choice ]]; then echo stdin >> "$HOME/actions"; fi
    [[ $CASE != start_error ]] || exit 17 ;;
esac
