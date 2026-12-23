#pragma once
// The 2 learned rules for version 5. Made by laptop/device_export.py (train.py or ml/run_all.py).
// Do not edit by hand. Learned by train.py with lam = 1500 mJ per mistake.
#define LEARNED_T 0.98f   // rule 1: listen (mic) if tree 1 confidence < LEARNED_T
#define LEARNED_U 0.00f   // rule 2: ask the laptop if tree 2 confidence < LEARNED_U
