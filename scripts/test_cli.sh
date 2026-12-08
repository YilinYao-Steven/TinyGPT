#!/bin/sh
set -eu
EXE=${1:-./tinygpt}
check() {
    prompt=$1
    expected=$2
    output=$($EXE --predict "$prompt")
    first=$(printf '%s\n' "$output" | sed -n '3p' | awk '{print $1}')
    if [ "$first" = "$expected" ]; then
        printf 'PASS %-28s -> %s\n' "$prompt" "$expected"
    else
        printf 'FAIL %-28s -> %s (got %s)\n' "$prompt" "$expected" "$first" >&2
        exit 1
    fi
}
check 'the dragon went to the' cave
check 'the robot went to the' lab
check 'the cat went to the' garden
check 'the dragon found a' key
check 'the robot found a' bolt
check 'the cat found a' fish
$EXE --inspect 'the dragon went to the' | grep -q 'Attention matrix'
$EXE --compare 'the dragon went to the' | grep -q 'Bigram'
printf 'PASS inspect and compare commands\n'
