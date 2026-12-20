#pragma once
// Learned offload policy. Made by train.py (lam = 1500 mJ per mistake). Do not edit by hand.
// Gate 1 inputs: tree 1 confidence, margin, feat[9], feat[10], feat[11]
// Gate 2 inputs: tree 2 confidence, margin, tree 1 confidence, feat[12], feat[13]
#include <math.h>
#define POLICY_READY 1
static const float GATE1_W[5] = {-1.31424651e+01f, 2.81720761e+00f, -8.17630244e+02f, 1.83731789e+01f, 7.40378103e+02f};
static const float GATE1_B = 6.56184856e+00f;
static const float GATE2_W[5] = {-5.23664714e+00f, -1.46048193e+00f, -8.53128024e-01f, 4.06680638e+01f, -5.08387853e+00f};
static const float GATE2_B = 2.21499938e+00f;
static const float CUT1 = 8.00000000e-02f;
static const float CUT2 = 1.20000000e-01f;

static float sigmoidf(float z) { return 1.0f / (1.0f + expf(-z)); }

// Chance that tree 1's answer is wrong. Climb to the mic if it's above CUT1.
static float gate1_pwrong(float conf, float margin, const float *f) {
  const float in[5] = {conf, margin, f[9], f[10], f[11]};
  float z = GATE1_B;
  for (int i = 0; i < 5; i++) z += GATE1_W[i] * in[i];
  return sigmoidf(z);
}

// Chance that tree 2's answer is wrong. Ask the laptop if it's above CUT2.
static float gate2_pwrong(float conf, float margin, float conf1, const float *f) {
  const float in[5] = {conf, margin, conf1, f[12], f[13]};
  float z = GATE2_B;
  for (int i = 0; i < 5; i++) z += GATE2_W[i] * in[i];
  return sigmoidf(z);
}
