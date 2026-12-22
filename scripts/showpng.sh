#!/bin/bash
for f in "$@"; do echo "$f"; printf "\033]1337;File=inline=1;width=90%%;preserveAspectRatio=1:%s\a\n" "$(base64 -w0 "$f")"; done
