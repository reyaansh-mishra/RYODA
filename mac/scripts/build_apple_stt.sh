#!/bin/sh
# Build the Apple Speech Recognition helper used by `--use-apple-speech-recog`.
# macOS only (SFSpeechRecognizer). Needs Xcode Command Line Tools for `swiftc`.
#
# Two things here are NOT optional:
#  - Info.plist must be embedded in __TEXT,__info_plist: without
#    NSSpeechRecognitionUsageDescription, TCC KILLS the process instead of prompting.
#  - The result is wrapped in AppleSTT.app. TCC does not prompt for a bare CLI binary
#    (requestAuthorization never returns), and an ad-hoc signature carrying
#    `com.apple.developer.speech-recognition` is SIGKILLed by AMFI. Launching the
#    bundle through LaunchServices (`open -n -W ... --args ...`) gets a real TCC
#    prompt for org.yoda.ryoda.apple-stt.
#
# Ad-hoc codesign keeps TCC's grant keyed to this exact bundle; rebuilding re-prompts.
set -eu

MAC_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
SRC="$MAC_DIR/native/apple-stt/main.swift"
PLIST="$MAC_DIR/native/apple-stt/Info.plist"
OUT_DIR="$MAC_DIR/bin"
BIN="$OUT_DIR/apple-stt"
APP="$OUT_DIR/AppleSTT.app"
APP_BIN="$APP/Contents/MacOS/apple-stt"

if [ "$(uname -s)" != "Darwin" ]; then
  echo "error: Apple Speech Recognition is macOS only" >&2
  exit 1
fi

mkdir -p "$OUT_DIR" "$APP/Contents/MacOS"

xcrun swiftc -O -o "$BIN" "$SRC" \
  -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$PLIST"

cp "$BIN" "$APP_BIN"
cp "$PLIST" "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"

if ! codesign --force --sign - "$APP" >/dev/null 2>&1; then
  echo "warning: ad-hoc codesign failed; TCC may re-prompt on every run" >&2
fi

echo "Built: $APP"
echo
echo "Try it (run through the bundle, not the bare binary):"
echo "  open -n -W \"$APP\" --args /path/to/clip.wav --locale en-IN --out /tmp/apple-stt.json"
echo "  cat /tmp/apple-stt.json"
