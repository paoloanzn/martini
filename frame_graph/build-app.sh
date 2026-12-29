#!/bin/sh
set -eu
cd "$(dirname "$0")"

name='Martini Frame Graph'
identifier=dev.martini.FrameGraph
mkdir -p .build
stage=$(mktemp -d "$PWD/.build/app.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/$name.app"
mkdir -p "$app/Contents/MacOS"
# SwiftPM can stamp the deployment target as the SDK, disabling Liquid Glass.
xcrun swiftc -swift-version 6 -O -whole-module-optimization -parse-as-library \
    -module-name MartiniFrameGraph -target "$(uname -m)-apple-macos15.0" \
    -sdk "$(xcrun --sdk macosx --show-sdk-path)" Sources/MartiniFrameGraph/*.swift \
    -o "$app/Contents/MacOS/$name"
plist="$app/Contents/Info.plist"
plutil -create xml1 "$plist"
plutil -insert CFBundleExecutable -string "$name" "$plist"
plutil -insert CFBundleName -string "$name" "$plist"
plutil -insert CFBundleIdentifier -string "$identifier" "$plist"
plutil -insert CFBundlePackageType -string APPL "$plist"
plutil -insert CFBundleShortVersionString -string "${APP_VERSION:-0.1.0}" "$plist"
plutil -insert CFBundleVersion -string "${APP_BUILD:-1}" "$plist"
plutil -insert LSMinimumSystemVersion -string 15.0 "$plist"
codesign --force --sign - "$app"
codesign --verify --strict "$app"

# Replace the bundle without modifying an executable mapped by a running viewer.
destination="$PWD/.build/$name.app"
if [ -e "$destination" ]; then
    test ! -L "$destination"
    test "$(plutil -extract CFBundleIdentifier raw "$destination/Contents/Info.plist")" = "$identifier"
    mv "$destination" "$stage/previous"
fi
mv "$app" "$destination" || {
    if [ -d "$stage/previous" ]; then mv "$stage/previous" "$destination"; fi
    exit 1
}
printf '%s\n' "$destination"
