#pragma once
// PLACEHOLDER. laptop/train.py overwrites this file with your trained tree.
// Until then tree 1 is never sure, so in run mode every window climbs the ladder.
#define MODEL1_READY 0
static int model1_predict(const float *x, float *conf) {
  (void)x;
  *conf = 0.0f;
  return 0;
}
