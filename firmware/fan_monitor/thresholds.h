#pragma once
// The 2 learned rules for version 5. Written by train.py (quick check) or by the ml/ code.
// Do not edit by hand. 0.80 / 0.80 are placeholders until the rules are learned.
#define LEARNED_T 0.80f   // rule 1: listen (mic) if tree 1 confidence < LEARNED_T
#define LEARNED_U 0.80f   // rule 2: ask the laptop if tree 2 confidence < LEARNED_U
