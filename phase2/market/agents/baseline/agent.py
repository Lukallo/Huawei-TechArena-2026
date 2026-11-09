#!/usr/bin/env python3
"""Baseline (a): re-offer the user's most recent click, else the most-clicked item. Market contract in run_round.py."""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import offerlib as ol  # noqa: E402

a = ol.parse_args()
req, hist, fb = ol.load(a)
ol.write_offers(a.out, [q["user_id"] for q in req], ol.recent_or_popular(req, hist))
