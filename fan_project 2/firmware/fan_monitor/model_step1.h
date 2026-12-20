#pragma once
// Made by train.py. Do not edit by hand.
#define MODEL1_READY 1
static int model1_predict(const float *x, float *conf, float *second) {
  if (x[1] <= 5.79626998e-03f) {
    *conf = 1.0000f; *second = 0.0000f; return 4;
  } else {
    if (x[0] <= 1.25127500e-02f) {
      if (x[2] <= 5.31796995e-03f) {
        if (x[6] <= 3.08499992e-01f) {
          *conf = 0.7051f; *second = 0.2560f; return 0;
        } else {
          *conf = 0.9149f; *second = 0.0468f; return 2;
        }
      } else {
        if (x[0] <= 1.02761500e-02f) {
          *conf = 0.9618f; *second = 0.0382f; return 3;
        } else {
          *conf = 0.5486f; *second = 0.4514f; return 2;
        }
      }
    } else {
      *conf = 1.0000f; *second = 0.0000f; return 1;
    }
  }
}
