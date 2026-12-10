#!/usr/bin/env bash
# Build a native CPU package from the pinned Eredu MLX backend.
set -euo pipefail
version=${1:?usage: package-cpu.sh VERSION TARGET}
target=${2:?usage: package-cpu.sh VERSION TARGET}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

case "$target" in
    x86_64-unknown-linux-gnu) exe=; extension=tar.gz ;;
    x86_64-pc-windows-msvc) exe=.exe; extension=zip; blas_dll=libopenblas.dll; machine=8664 ;;
    aarch64-pc-windows-msvc) exe=.exe; extension=zip; blas_dll=openblas.dll; machine=aa64 ;;
    *) echo "unsupported CPU package target: $target" >&2; exit 1 ;;
esac
[[ $(rustc -vV | sed -n 's/^host: //p') == "$target" ]]
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cargo build --locked --release --features mlx --target-dir target \
    --message-format=json-render-diagnostics > "$stage/build.json"

pkg="$stage/eredu-plugin"
mkdir -p "$pkg/licenses" dist
cp "target/release/eredu-plugin$exe" README.md LICENSE "$pkg/"
sed -e "s/^version = .*/version = \"${version#v}\"/" \
    -e "s/^command = .*/command = \"eredu-plugin$exe\"/" \
    plugin.toml > "$pkg/plugin.toml"

safemlx=$(cargo metadata --locked --features mlx --format-version 1 |
    jq -ec '.packages[] | select(.name == "safemlx-sys")')
safemlx_manifest=$(jq -er '.manifest_path' <<< "$safemlx")
if [[ -n "$exe" ]]; then
    safemlx_manifest=$(cygpath -u "$safemlx_manifest")
fi
safemlx_dir=$(dirname "$safemlx_manifest")
cp "$safemlx_dir/../LICENSE-APACHE" "$pkg/licenses/Eredu-APACHE"
cp "$safemlx_dir/../LICENSE-MIT" "$pkg/licenses/Eredu-MIT"
cp "$safemlx_dir/src/mlx-c/LICENSE" "$pkg/licenses/MLX-C"
cp "$safemlx_dir/vendor/SOURCES.md" "$pkg/licenses/MLX-SOURCES.md"
cp "$safemlx_dir/src/mlx-c/patches/mlx-cpu-softmax-reduction.patch" "$pkg/licenses/MLX-SLEEF.patch"
tar -xOf "$safemlx_dir/vendor/mlx-v0.32.3.tar.gz" mlx-0.32.3/LICENSE > "$pkg/licenses/MLX"
tar -xOf "$safemlx_dir/vendor/fmt-12.1.0.tar.gz" fmt-12.1.0/LICENSE > "$pkg/licenses/fmt"
tar -xOf "$safemlx_dir/vendor/json-v3.11.3.tar.xz" json/LICENSE.MIT > "$pkg/licenses/nlohmann-json"

if [[ -n "$exe" ]]; then
    # Cargo's build cache layout can change independently of the target directory.
    safemlx_id=$(jq -er '.id' <<< "$safemlx")
    safemlx_out=$(jq -ers --arg id "$safemlx_id" '
        [ .[] | select(.reason == "build-script-executed" and .package_id == $id) | .out_dir ]
        | unique
        | if length == 1 then .[0] else error("expected one safemlx-sys build output") end
    ' "$stage/build.json")
    safemlx_out=$(cygpath -u "$safemlx_out")
    for dll in mlx.dll mlxc.dll "$blas_dll"; do
        for dir in "$safemlx_out"/{.,bin,build,build/bin}; do
            if [[ -f $dir/$dll ]]; then
                cp "$dir/$dll" "$pkg/"
                break
            fi
        done
        [[ -f $pkg/$dll ]] || { echo "Missing $dll in $safemlx_out" >&2; exit 1; }
    done
    # Windows ARM64 can also execute x64 binaries, so a launch alone does
    # not establish that the archive contains native binaries.
    for binary in "$pkg/eredu-plugin$exe" "$pkg/"*.dll; do
        pe_offset=$(od -An -tu4 -j 60 -N 4 "$binary")
        actual_machine=$(od -An -tx2 -j "$((pe_offset + 4))" -N 2 "$binary" | tr -d '[:space:]')
        if [[ $actual_machine != "$machine" ]]; then
            echo "Unexpected PE machine $actual_machine for ${binary##*/}, expected $machine" >&2
            exit 1
        fi
    done
    cp "$safemlx_out/build/_deps/dlfcn-win32-src/COPYING" "$pkg/licenses/dlfcn-win32"
    # The OpenBLAS 0.3.33 Windows binary distribution omits LICENSE.
    curl --fail --silent --show-error --location \
        https://raw.githubusercontent.com/OpenMathLib/OpenBLAS/62bcfb0dc9f1cfa685fc04135c50e2780c303137/LICENSE \
        --output "$pkg/licenses/OpenBLAS"
    (cd "$pkg/licenses" && printf '%s  %s\n' \
        190b5a9c8d9723fe958ad33916bd7346d96fab3c5ea90832bb02d854f620fcff OpenBLAS | sha256sum -c -)
fi

# Run from the staging directory so the Windows loader uses the bundled DLLs.
(cd "$pkg" && "./eredu-plugin$exe" --version)

versioned="dist/eredu-plugin-$version-$target.$extension"
alias="dist/eredu-plugin-$target.$extension"
if [[ "$extension" == zip ]]; then
    # shellcheck disable=SC2016 # PowerShell expands its own environment variables.
    EREDU_ARCHIVE=$(cygpath -w "$root/$versioned") EREDU_PACKAGE=$(cygpath -w "$pkg") \
        powershell.exe -NoProfile -NonInteractive -Command \
        'Compress-Archive -LiteralPath $env:EREDU_PACKAGE -DestinationPath $env:EREDU_ARCHIVE -Force'
else
    tar -czf "$versioned" -C "$stage" eredu-plugin
fi
cp "$versioned" "$alias"
(cd dist
    for name in "${versioned##*/}" "${alias##*/}"; do
        sha256sum "$name" > "$name.sha256"
    done
)
