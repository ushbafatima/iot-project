// Learn to Offload: fan health monitor on an ESP32 S3
// Record mode: streams 16 summary numbers per window over USB for record.py.
// Run mode: tree 1 -> (mic + tree 2) -> laptop, lights the LEDs, reports over MQTT.
//
// Serial / MQTT commands (type in record.py, the Serial Monitor, or fog_server.py):
//   r  record mode     x  run mode
//   g  start/stop recording      l0..l4  pick the fault label
//   v1..v4  pick the version     t0.80   set the confidence threshold
//   ?  print status

#include <Preferences.h>
#include "fan_config.h"
#include "sensors.h"
#include "fan_features.h"
#include "model_step1.h"
#include "model_step2.h"
#include "net.h"

enum Mode { MODE_RECORD = 0, MODE_RUN = 1 };

static Preferences prefs;
static int mode = MODE_RECORD;
static int version = DEFAULT_VERSION;
static float threshold = DEFAULT_THRESHOLD;
static int label = 0;
static bool recording = false;
static uint32_t winId = 0;
static float feat[N_FEAT];

// ---------- buttons (interrupts, so presses are never missed) ----------
static volatile bool btnRecHit = false, btnLabelHit = false;
static volatile uint32_t btnRecT = 0, btnLabelT = 0;
void IRAM_ATTR isrRec()   { uint32_t t = millis(); if (t - btnRecT > 250)   { btnRecT = t;   btnRecHit = true; } }
void IRAM_ATTR isrLabel() { uint32_t t = millis(); if (t - btnLabelT > 250) { btnLabelT = t; btnLabelHit = true; } }

static void leds(bool r, bool g, bool c) {
  digitalWrite(PIN_LED_RED, r);
  digitalWrite(PIN_LED_GREEN, g);
  digitalWrite(PIN_LED_CLEAR, c);
}

static void beep(int times, int ms = 70) {
  for (int i = 0; i < times; i++) {
    digitalWrite(PIN_BUZZER, HIGH); delay(ms);
    digitalWrite(PIN_BUZZER, LOW);  delay(ms);
  }
}

static void saveSettings() {
  prefs.putInt("mode", mode);
  prefs.putInt("ver", version);
  prefs.putFloat("thr", threshold);
}

static void printStatus() {
  Serial.printf("STATUS mode=%s version=%d threshold=%.2f label=%s recording=%d mpu=%d ina=%d models=%d/%d\n",
                mode == MODE_RUN ? "run" : "record", version, threshold, LABELS[label], recording,
                mpuOk, inaOk, MODEL1_READY, MODEL2_READY);
}

static void handleCommand(const char *cmd) {
  while (*cmd == ' ') cmd++;
  if (!*cmd) return;
  switch (cmd[0]) {
    case 'r': mode = MODE_RECORD; recording = false; saveSettings(); leds(0, 0, 0); break;
    case 'x': mode = MODE_RUN; recording = false; saveSettings(); leds(0, 0, 0); wifiBegin(); break;
    case 'g': recording = !recording; break;
    case 'l': { int v = atoi(cmd + 1); if (v >= 0 && v < N_LABELS) label = v; } break;
    case 'v': { int v = atoi(cmd + 1); if (v >= 1 && v <= 4) { version = v; saveSettings(); } } break;
    case 't': { float v = atof(cmd + 1); if (v > 0 && v <= 1) { threshold = v; saveSettings(); } } break;
    case '?': break;
    default: Serial.printf("Unknown command: %s\n", cmd); return;
  }
  printStatus();
}

static void readSerial() {
  static char line[32];
  static int n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      line[n] = 0;
      if (n) handleCommand(line);
      n = 0;
    } else if (n < (int)sizeof(line) - 1) {
      line[n++] = c;
    }
  }
}

static void readButtons() {
  if (btnRecHit) {
    btnRecHit = false;
    if (mode == MODE_RECORD) {
      recording = !recording;
      beep(recording ? 1 : 2);
      printStatus();
    }
  }
  if (btnLabelHit) {
    btnLabelHit = false;
    if (mode == MODE_RECORD) {
      label = (label + 1) % N_LABELS;
      beep(label + 1, 50);                 // 1 beep = normal, 2 = imbalance, ...
    } else {
      version = version % 4 + 1;
      saveSettings();
      beep(version, 50);                   // beeps = version number
    }
    printStatus();
  }
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_CLEAR, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_BTN_REC, INPUT_PULLUP);
  pinMode(PIN_BTN_LABEL, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_BTN_REC), isrRec, FALLING);
  attachInterrupt(digitalPinToInterrupt(PIN_BTN_LABEL), isrLabel, FALLING);

  // Lamp test: you should see all three LEDs and hear one beep.
  leds(1, 1, 1); beep(1, 120); delay(300); leds(0, 0, 0);

  prefs.begin("fan", false);
  mode = prefs.getInt("mode", MODE_RECORD);
  version = prefs.getInt("ver", DEFAULT_VERSION);
  threshold = prefs.getFloat("thr", DEFAULT_THRESHOLD);

  sensorsBegin();
  Serial.println("\n=== Learn to Offload: fan monitor ===");
  if (!mpuOk) Serial.println("ERROR: MPU6050 not found at 0x68. Check VCC, GND, SDA (GPIO 8), SCL (GPIO 9).");
  if (!inaOk) Serial.println("Note: INA219 not found at 0x40. Fine for now, current will show as nan.");
  printStatus();
  if (mode == MODE_RUN) wifiBegin();
}

static void recordWindow() {
  inaReset();
  captureAccel();
  accelFeatures(feat);
  micOn();
  captureMic();
  micOff();
  micFeatures(feat + N_ACC_FEAT);

  digitalWrite(PIN_LED_RED, recording);
  static bool blink = false;
  blink = !blink;
  digitalWrite(PIN_LED_GREEN, blink);                         // blinks once per window

  Serial.printf("D,%d,%d", recording ? 1 : 0, label);
  for (int i = 0; i < N_FEAT; i++) Serial.printf(",%.6g", feat[i]);
  Serial.println();
}

static void runWindow() {
  uint32_t t0 = millis();
  inaReset();
  winId++;
  captureAccel();
  accelFeatures(feat);

  int cls = -1, step = 1;
  float conf = 0;
  bool fail = false;

  if (version == 2) {                                   // cloud only
    step = 3;
    fail = !offload(winId, feat, N_ACC_FEAT, cls, conf);
  } else {
    cls = model1_predict(feat, &conf);
    if (version == 1 || conf >= threshold) {
      step = 1;
    } else if (version == 3) {                          // tree 1 then laptop
      int c; float cf;
      if (offload(winId, feat, N_ACC_FEAT, c, cf)) { cls = c; conf = cf; step = 3; }
      else fail = true;
    } else {                                            // full ladder
      micOn(); captureMic(); micOff();
      micFeatures(feat + N_ACC_FEAT);
      float cf2;
      int c2 = model2_predict(feat, &cf2);
      if (cf2 >= threshold) { cls = c2; conf = cf2; step = 2; }
      else {
        int c3; float cf3;
        if (offload(winId, feat, N_FEAT, c3, cf3)) { cls = c3; conf = cf3; step = 3; }
        else { cls = c2; conf = cf2; step = 2; fail = true; }
      }
    }
  }

  uint32_t ms = millis() - t0;
  float mA = inaAvg();

  bool alert = (cls > 0);
  leds(alert, step < 3 && cls >= 0, step == 3 && !fail);
  if (alert) beep(1, 40);

  const char *name = (cls >= 0 && cls < N_LABELS) ? LABELS[cls] : "unknown";
  Serial.printf("#%lu v%d step %d  %-11s conf %.2f  %.1f mA  %lu ms%s\n",
                (unsigned long)winId, version, step, name, conf, mA, (unsigned long)ms, fail ? "  (laptop didn't answer)" : "");

  char msg[120];
  snprintf(msg, sizeof(msg), "%lu,%d,%d,%d,%.3f,%.2f,%lu,%d",
           (unsigned long)winId, version, step, cls, conf, mA, (unsigned long)ms, fail ? 1 : 0);
  publishStatus(msg);
}

void loop() {
  readSerial();
  readButtons();
  netLoop();
  if (!mpuOk) {                                         // blink red until the MPU6050 is wired right
    static bool on = false;
    on = !on;
    digitalWrite(PIN_LED_RED, on);
    delay(300);
    static uint32_t last = 0;
    if (millis() - last > 3000) { last = millis(); sensorsBegin(); if (mpuOk) Serial.println("MPU6050 found."); }
    return;
  }
  if (mode == MODE_RECORD) recordWindow();
  else runWindow();
}
