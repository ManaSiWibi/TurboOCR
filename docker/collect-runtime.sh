#!/usr/bin/env bash
# Run in the pinned NGC build stage. Keep the driver on the host.
set -euo pipefail
root=/runtime
lib=$root/usr/local/lib
mkdir -p "$lib"
tools=(/usr/sbin/nginx /usr/bin/{envsubst,wget,curl} /app/bin/fastpdf2png)
cp -L --parents "${tools[@]}" /usr/sbin/gosu /etc/ssl/certs/ca-certificates.crt "$root"
# Plugins, builder resources and CUDA providers loaded by name aren't in ldd.
plugins=(/usr/lib/*-linux-gnu/libnvinfer_builder_resource_*.so.*
         /usr/lib/*-linux-gnu/libnvinfer_plugin.so.11
         /usr/lib/*-linux-gnu/libcudnn*.so.9
         /usr/local/cuda/lib64/{libnvrtc.so.13,libnvrtc-builtins.so.13.5,libnvJitLink.so.13}
         /usr/local/lib/libonnxruntime_providers_*.so)
cp -L "${plugins[@]}" "$lib/"
ldd /app/build/turboocr-server "${tools[@]}" "${plugins[@]}" |
  awk '$2 == "=>" && $3 ~ /^\// {print $3}' | sort -u |
  while read -r path; do
    case ${path##*/} in
      libcuda.so.*|libnvidia-*|libc.so.*|libm.so.*|libpthread.so.*|libdl.so.*|librt.so.*) continue ;;
    esac
    cp -L "$path" "$lib/"
  done
