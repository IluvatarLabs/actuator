#!/bin/sh
cd /app && timeout 10 python3 -S /verifier/check_add.py > /logs/verifier/reward.txt 2>/dev/null || echo 0 > /logs/verifier/reward.txt
