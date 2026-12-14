#!/bin/sh
if [ "$(cat /app/hello.txt 2>/dev/null | tr -d '\r' | sed -e 's/[[:space:]]*$//')" = "Hello, Actuator" ]; then echo 1; else echo 0; fi > /logs/verifier/reward.txt
