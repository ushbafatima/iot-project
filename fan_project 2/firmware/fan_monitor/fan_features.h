#pragma once
#include <math.h>
#include "sensors.h"

// 12 vibration numbers + 4 sound numbers. Same order as laptop/common.py:
//  0 sd_x   1 sd_y   2 sd_z      (spread of each axis, g)
//  3 p2p_x  4 p2p_y  5 p2p_z     (peak to peak, g)
//  6 zcr_x  7 zcr_y  8 zcr_z     (how often the axis crosses its mean: a rough pitch)
//  9 mag_sd 10 mag_p2p 11 mag_jerk (overall shake strength and roughness)
// 12 mic_rms 13 mic_p2p 14 mic_zcr 15 mic_diff
#define N_ACC_FEAT 12
#define N_MIC_FEAT 4
#define N_FEAT     16

static const float ACC_SCALE = 1.0f / 8192.0f;      // +-4 g range
static float magBuf[ACC_N];

static void axisStats(int ax, float &sd, float &p2p, float &zcr) {
  double sum = 0;
  int16_t mn = 32767, mx = -32768;
  for (int i = 0; i < ACC_N; i++) {
    int16_t v = accBuf[i][ax];
    sum += v;
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  float mean = sum / ACC_N;
  double ss = 0;
  int z = 0;
  float prev = accBuf[0][ax] - mean;
  for (int i = 0; i < ACC_N; i++) {
    float d = accBuf[i][ax] - mean;
    ss += d * d;
    if ((d >= 0) != (prev >= 0)) z++;
    prev = d;
  }
  sd  = sqrtf(ss / ACC_N) * ACC_SCALE;
  p2p = (mx - mn) * ACC_SCALE;
  zcr = (float)z / ACC_N;
}

static void accelFeatures(float *f) {
  for (int ax = 0; ax < 3; ax++) axisStats(ax, f[ax], f[3 + ax], f[6 + ax]);

  double sum = 0;
  float mn = 1e9f, mx = -1e9f;
  for (int i = 0; i < ACC_N; i++) {
    float x = accBuf[i][0], y = accBuf[i][1], z = accBuf[i][2];
    float m = sqrtf(x * x + y * y + z * z) * ACC_SCALE;
    magBuf[i] = m;
    sum += m;
    if (m < mn) mn = m;
    if (m > mx) mx = m;
  }
  float mean = sum / ACC_N;
  double ss = 0, jerk = 0;
  for (int i = 0; i < ACC_N; i++) {
    float d = magBuf[i] - mean;
    ss += d * d;
    if (i > 0) jerk += fabsf(magBuf[i] - magBuf[i - 1]);
  }
  f[9]  = sqrtf(ss / ACC_N);
  f[10] = mx - mn;
  f[11] = jerk / (ACC_N - 1);
}

// f points at feat + 12
static void micFeatures(float *f) {
  const float S = 3.3f / 4095.0f;                   // volts
  double sum = 0;
  uint16_t mn = 65535, mx = 0;
  for (int i = 0; i < MIC_N; i++) {
    uint16_t v = micBuf[i];
    sum += v;
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  float mean = sum / MIC_N;
  double ss = 0, diff = 0;
  int z = 0;
  float prev = micBuf[0] - mean;
  for (int i = 0; i < MIC_N; i++) {
    float d = micBuf[i] - mean;
    ss += d * d;
    if ((d >= 0) != (prev >= 0)) z++;
    if (i > 0) diff += fabsf((float)micBuf[i] - (float)micBuf[i - 1]);
    prev = d;
  }
  f[0] = sqrtf(ss / MIC_N) * S;
  f[1] = (mx - mn) * S;
  f[2] = (float)z / MIC_N;
  f[3] = diff / (MIC_N - 1) * S;
}
