#!/bin/bash
# n=3..100 queue (2026-11-27): rank map first, then p=2 arrival share n=51..100, then p=3,4,5 arrival share n<=50.
# p=2 for n<=50 lives in restarts_p2p5.json (extend_survey.py).
cd "$(dirname "$0")"
python3 survey_full.py rank 3 100 10 > survey_rank.log 2>&1
python3 survey_full.py p2 51 100 10 > survey_p2.log 2>&1
for p in 3 4 5; do python3 survey_full.py p$p 3 50 10 > survey_p$p.log 2>&1; done
