#pragma once
// Made by train.py or ml/ (laptop/firmware_export.py). Do not edit by hand.
#define MODEL1_READY 1
static int model1_predict(const float *x, float *conf) {
  if (x[1] <= 5.79626998e-03f) {
    *conf = 1.0000f; return 4;
  } else {
    if (x[0] <= 1.25127500e-02f) {
      if (x[2] <= 5.31796995e-03f) {
        if (x[6] <= 3.08499992e-01f) {
          *conf = 0.7051f; return 0;
        } else {
          *conf = 0.9149f; return 2;
        }
      } else {
        if (x[0] <= 1.02761500e-02f) {
          *conf = 0.9618f; return 3;
        } else {
          *conf = 0.5486f; return 2;
        }
      }
    } else {
      *conf = 1.0000f; return 1;
    }
  }
}
