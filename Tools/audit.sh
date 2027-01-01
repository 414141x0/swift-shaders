#!/bin/zsh
# Compiles every module as Embedded Swift with strict memory safety and warnings as errors, and checks that none of them says `unsafe`.
# Build the package once before: that fetches what it depends on. Usage: Tools/audit.sh [path to swiftc].
set -e
root=${0:A:h:h}
swiftc=${1:-swiftc}
out=$(mktemp -d)
trap "rm -rf '$out'" EXIT
export SDKROOT=${SDKROOT:-$(xcrun --show-sdk-path)}
sync=$root/.build/checkouts/swift-sync/Sources
flags=(-O -wmo -package-name swift_shaders -parse-as-library -swift-version 6 -enable-experimental-feature Embedded -enable-experimental-feature Lifetimes
       -enable-experimental-feature RawLayout -enable-experimental-feature StaticExclusiveOnly -enable-experimental-feature Extern -enable-experimental-feature BuiltinModule
       -strict-memory-safety -I $out -Xcc -fmodule-map-file=$sync/CSync/include/module.modulemap)
failed=0
# The program that writes the macros down runs on this machine, and is no part of an app.
$swiftc -O -swift-version 6 -parse-as-library -module-name ShaderDialectPlugin -o $out/plugin $root/Sources/ShaderDialectPlugin/*.swift
flags+=(-load-plugin-executable $out/plugin#ShaderDialectPlugin)
for m in Sync ShaderIR AIR Shaders ShaderDialect ShaderShapes ShaderRays ShaderTensors ShaderCommands; do
    if [[ $m = Sync ]] { folder=$sync/Sync; more=() } else { folder=$root/Sources/$m; more=(-warnings-as-errors) }
    if $swiftc $flags $more -module-name $m -emit-module -emit-module-path $out/$m.swiftmodule -emit-object -o $out/$m.o $folder/**/*.swift 2> $out/log; then
        print "$m: ok ($(stat -f %z $out/$m.o) bytes)"
    else
        print "$m: FAILED"; grep -E "error:|warning:|Stack dump" -A3 $out/log | head -40 || tail -20 $out/log; failed=1
    fi
    [[ $m = Sync ]] && continue
    # Comments may use the word.
    if sed 's,//.*,,' $folder/**/*.swift | grep -nE '(^|[^a-zA-Z])(unsafe|@safe|@unchecked)([^a-zA-Z]|$)|Unsafe[A-Z][a-zA-Z]*Pointer'; then
        print "$m: contains unsafe code"; failed=1
    fi
done
exit $failed
