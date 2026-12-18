#!/bin/bash
# Software GPU for agents: Chrome's WebGPU (Dawn, npm "webgpu") on Mesa's CPU renderer (lavapipe).
# Needs Debian 13 on arm64 and 260 MB of free disk. Unpacks 210 MB into $D and installs nothing on the system.
set -euo pipefail
D=${SOFTWARE_GPU_DIR:-$HOME/.cache/software-gpu}
R=$D/root; LIB=usr/lib/aarch64-linux-gnu
mkdir -p "$D/deb" "$R" "$D/dawn"; cd "$D/deb"
apt-get download mesa-vulkan-drivers libllvm19 libvulkan1 libz3-4 libedit2 libxml2 libicu76 libdrm2 libdrm-amdgpu1 \
	libwayland-client0 libx11-xcb1 libxcb-dri3-0 libxcb-present0 libxcb-randr0 libxcb-sync1 libxcb-xfixes0 libxshmfence1 ||
	{ echo "If apt does not know these packages, run 'sudo apt-get update' and try again."; exit 1; }
for f in *.deb; do
	case $f in
		mesa-vulkan-drivers_*) want=('*libvulkan_lvp.so') ;; # only the CPU driver
		libicu76_*) want=('*/libicuuc.so*' '*/libicudata.so*') ;;
		*) want=("*/$LIB/*") ;;
	esac
	dpkg-deb --fsys-tarfile "$f" | tar -x -C "$R" --wildcards "${want[@]}"
done
rm -f ./*.deb
curl -fsSL https://registry.npmjs.org/webgpu/-/webgpu-0.6.2.tgz -o "$D/webgpu.tgz"
sum=$(openssl dgst -sha512 -binary "$D/webgpu.tgz" | base64 -w0)
[ "$sum" = "3L4GfmqJLvYUIEWJngEQY+2HQiUlAFkg8+P8NDDj3Xx5hHHIFO/r8JW+ynfqBj7kHN4mbnwO74uB+lrRtLhp4Q==" ] || { echo "webgpu-0.6.2.tgz has the wrong checksum"; exit 1; }
tar -xzf "$D/webgpu.tgz" -C "$D/dawn" --wildcards '*/linux-arm64/*'; rm -f "$D/webgpu.tgz"
printf '{"ICD":{"api_version":"1.4.305","library_path":"%s"},"file_format_version":"1.0.0"}\n' "$R/$LIB/libvulkan_lvp.so" > "$D/lvp_icd.json"
cat > "$D/env.sh" <<ENV
# The CPU driver is the only one allowed. The guest also has a driver that passes through to the owner's real GPU.
export SOFTWARE_GPU_DIR=$D LD_LIBRARY_PATH=$R/$LIB VK_DRIVER_FILES=$D/lvp_icd.json VK_ICD_FILENAMES=$D/lvp_icd.json
export VK_LOADER_LAYERS_DISABLE='~all~' LP_NUM_THREADS=\${LP_NUM_THREADS:-3}
ENV
echo "Ready. Next: . $D/env.sh"
