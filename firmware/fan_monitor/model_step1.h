#pragma once
// Made by train.py. Do not edit by hand.
#define MODEL1_READY 1
static int model1_predict(const float *x, float *conf) {
  if (x[1] <= 5.76871494e-03f) {
    *conf = 1.0000f; return 4;
  } else {
    if (x[0] <= 1.24924001e-02f) {
      if (x[2] <= 5.21997013e-03f) {
        if (x[6] <= 3.09499994e-01f) {
          *conf = 0.6903f; return 0;
        } else {
          *conf = 0.8827f; return 2;
        }
      } else {
        if (x[2] <= 5.74485003e-03f) {
          *conf = 0.5046f; return 2;
        } else {
          *conf = 0.9743f; return 3;
        }
      }
    } else {
      *conf = 1.0000f; return 1;
    }
  }
}
