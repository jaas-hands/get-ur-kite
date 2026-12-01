"""Closed-loop (live simulator) evaluation of J1 decoders inside KITE's Oracle-Intent rollout.

j1_rollout_adapter: a hand-agnostic J1 action decoder for KITE's rollout (Barrett, Wuji, Allegro).
execution_trace:    per-step actual states / controls / object contacts, any floating hand.
See docs/closed_loop_sim.md.
"""
