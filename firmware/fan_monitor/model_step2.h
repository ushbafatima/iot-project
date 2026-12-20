#pragma once
// Made by train.py or ml/ (laptop/firmware_export.py). Do not edit by hand.
#define MODEL2_READY 1
static int model2_predict(const float *x, float *conf) {
  if (x[9] <= 4.29537008e-03f) {
    *conf = 1.0000f; return 4;
  } else {
    if (x[1] <= 1.15554999e-02f) {
      if (x[13] <= 3.80768999e-01f) {
        if (x[3] <= 4.93774489e-02f) {
          if (x[14] <= 3.31499994e-01f) {
            *conf = 0.9486f; return 0;
          } else {
            *conf = 0.8750f; return 2;
          }
        } else {
          if (x[11] <= 5.53968502e-03f) {
            *conf = 0.6829f; return 0;
          } else {
            *conf = 0.8696f; return 2;
          }
        }
      } else {
        if (x[2] <= 5.64647489e-03f) {
          if (x[13] <= 4.58937988e-01f) {
            *conf = 0.5312f; return 2;
          } else {
            *conf = 0.9672f; return 2;
          }
        } else {
          if (x[0] <= 1.11814002e-02f) {
            *conf = 0.9719f; return 3;
          } else {
            *conf = 0.9167f; return 2;
          }
        }
      }
    } else {
      *conf = 1.0000f; return 1;
    }
  }
}
