#!/bin/sh
set -eu
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
export HOME="$root" XDG_CONFIG_HOME="$root/config"
mkdir -p "$XDG_CONFIG_HOME/gigadictator"
file="$XDG_CONFIG_HOME/gigadictator/config"
binary="$HOME/.local/bin/gigadictator"
unit="$XDG_CONFIG_HOME/systemd/user/gigadictator.service"
printf 'speech2text_key = XF86Launch6\nspeech2text_paste_key = XF86Launch7\n' > "$file"
cp "$file" "$root/want"
make -s HOME="$HOME" XDG_CONFIG_HOME="$XDG_CONFIG_HOME" install
make -s HOME="$HOME" XDG_CONFIG_HOME="$XDG_CONFIG_HOME" install
cmp "$file" "$root/want"
test -x "$binary"
cmp "$1" "$binary"
grep -Fxq 'ExecStart=%h/.local/bin/gigadictator' "$unit"
grep -Fxq 'Environment=GIGADICTATOR_SERVICE=1' "$unit"
make -s HOME="$HOME" XDG_CONFIG_HOME="$XDG_CONFIG_HOME" uninstall
cmp "$file" "$root/want"
test ! -e "$binary"
test ! -e "$unit"
