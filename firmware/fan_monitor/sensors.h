#pragma once
#include <Wire.h>
#include <Adafruit_INA219.h>
#include "fan_config.h"

#define MPU_ADDR 0x68

static int16_t  accBuf[ACC_N][3];
static uint16_t micBuf[MIC_N];
static Adafruit_INA219 ina219;
static bool mpuOk = false, inaOk = false;

// ---------- INA219: time weighted average current over one whole cycle ----------
// Readings come at different rates (every 50 ms in a vibration window, every 5 ms while
// waiting for the laptop), so each reading counts for the time since the previous one.
static double curSum = 0, curT = 0;      // mA x us, us
static uint32_t curLast = 0;
static void inaReset() { curSum = 0; curT = 0; curLast = micros(); }
static void inaTick() {
  if (!inaOk) return;
  uint32_t now = micros();
  double dt = (double)(uint32_t)(now - curLast);
  curLast = now;
  curSum += ina219.getCurrent_mA() * dt;
  curT += dt;
}
static float inaAvg() { return curT > 0 ? (float)(curSum / curT) : NAN; }

// ---------- MPU6050 (raw registers, no library needed) ----------
static void mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

static bool mpuRead(int16_t *a) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);                                   // ACCEL_XOUT_H
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU_ADDR, 6) != 6) return false;
  for (int i = 0; i < 3; i++) {
    uint8_t hi = Wire.read(), lo = Wire.read();
    a[i] = (int16_t)((hi << 8) | lo);
  }
  return true;
}

static bool sensorsBegin() {
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);                              // fast enough for 1,000 reads a second

  Wire.beginTransmission(MPU_ADDR);
  mpuOk = (Wire.endTransmission() == 0);
  if (mpuOk) {
    mpuWrite(0x6B, 0x00);   // wake up
    delay(50);
    mpuWrite(0x19, 0x00);   // sample rate divider: 1 kHz
    mpuWrite(0x1A, 0x01);   // low pass filter: accel 184 Hz
    mpuWrite(0x1C, 0x08);   // accel range +-4 g (8192 per g)
  }

  inaOk = ina219.begin(&Wire);

  pinMode(PIN_MIC_PWR, OUTPUT);
  digitalWrite(PIN_MIC_PWR, MIC_ALWAYS_ON ? HIGH : LOW);
  analogReadResolution(12);
  return mpuOk;
}

// One second of vibration, 1,000 samples, evenly spaced.
static int accFails = 0;                              // failed reads in the last window (shown in the demo printout)
static bool captureAccel() {
  const uint32_t period = 1000000UL / ACC_HZ;
  uint32_t t = micros();
  int fails = 0;
  for (int i = 0; i < ACC_N; i++) {
    while ((int32_t)(micros() - t) < 0) {}
    t += period;
    if (!mpuRead(accBuf[i])) {
      fails++;
      if (i > 0) memcpy(accBuf[i], accBuf[i - 1], sizeof(accBuf[0]));
      else memset(accBuf[i], 0, sizeof(accBuf[0]));
    }
    if (i % 50 == 0) inaTick();
  }
  accFails = fails;
  return fails < ACC_N / 10;
}

static void micOn()  { if (!MIC_ALWAYS_ON) { digitalWrite(PIN_MIC_PWR, HIGH); delay(MIC_WARMUP_MS); } }
static void micOff() { if (!MIC_ALWAYS_ON) digitalWrite(PIN_MIC_PWR, LOW); }

// 0.25 s of sound, 1,000 samples at 4,000 a second.
static void captureMic() {
  const uint32_t period = 1000000UL / MIC_HZ;
  uint32_t t = micros();
  for (int i = 0; i < MIC_N; i++) {
    while ((int32_t)(micros() - t) < 0) {}
    t += period;
    micBuf[i] = analogRead(PIN_MIC_OUT);
    if (i % 400 == 0) inaTick();
  }
}
