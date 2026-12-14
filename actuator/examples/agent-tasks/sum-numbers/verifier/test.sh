#!/bin/sh
if [ "$(tr -d '[:space:]' < /app/answer.txt 2>/dev/null)" = 26 ]; then echo 1; else echo 0; fi > /logs/verifier/reward.txt
