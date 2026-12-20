#pragma once
// Made by train.py. Do not edit by hand.
#define MODEL2_READY 1
static int model2_predict(const float *x, float *conf) {
  if (x[9] <= 4.32882993e-03f) {
    *conf = 1.0000f; return 4;
  } else {
    if (x[1] <= 1.16134998e-02f) {
      if (x[12] <= 8.69823508e-02f) {
        if (x[12] <= 8.52089003e-02f) {
          if (x[2] <= 4.74200491e-03f) {
            *conf = 0.8750f; return 2;
          } else {
            *conf = 1.0000f; return 2;
          }
        } else {
          if (x[14] <= 3.27875003e-01f) {
            *conf = 0.9522f; return 0;
          } else {
            *conf = 0.9167f; return 2;
          }
        }
      } else {
        if (x[2] <= 5.48922503e-03f) {
          if (x[0] <= 8.79710028e-03f) {
            *conf = 0.5845f; return 2;
          } else {
            *conf = 0.9502f; return 2;
          }
        } else {
          if (x[12] <= 1.14418000e-01f) {
            *conf = 0.9397f; return 3;
          } else {
            *conf = 0.9630f; return 2;
          }
        }
      }
    } else {
      *conf = 1.0000f; return 1;
    }
  }
}
