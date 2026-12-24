#!/bin/bash
# Store a secret for op-bridge without it ever appearing in a chat or a shell history line.
# Usage: bash scripts/set-secret.sh GEMINI_API_KEY
set -e
NAME="${1:-}"
case "$#:$NAME" in
  1:GEMINI_API_KEY) ;;      # the only one the bridge reads
  *)                                                                # it may be a key in the wrong place, so it is not repeated
    echo "Nothing was saved. Type only GEMINI_API_KEY after set-secret.sh, and the key itself when it asks." >&2
    [ $# -eq 0 ] || echo "If that was a key, your shell's history has it now: make a new one and delete the old one." >&2
    exit 1 ;;
esac
DIR="$HOME/Music/op-bridge"; FILE="$DIR/secrets.env"
mkdir -p "$DIR"; chmod 700 "$DIR"
printf '%s (input hidden): ' "$NAME"
read -rs VALUE; echo
[ -n "$VALUE" ] || { echo "nothing entered"; exit 1; }
touch "$FILE"; chmod 600 "$FILE"
grep -v "^${NAME}=" "$FILE" > "$FILE.tmp" || true
printf '%s=%s\n' "$NAME" "$VALUE" >> "$FILE.tmp"
mv "$FILE.tmp" "$FILE"; chmod 600 "$FILE"
unset VALUE
echo "saved $NAME to $FILE"
