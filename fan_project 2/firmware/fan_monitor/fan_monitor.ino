// Learn to Offload: fan health monitor on an ESP32 S3 (the edge node)
//
// Record mode: streams 16 summary numbers per window over USB for record.py (training data).
// Run mode:    the help ladder. 1 vibration (tree 1) -> 2 mic (tree 2) -> 3 laptop (Random Forest).
//              v4 uses the LEARNED policy in policy.h to decide when climbing is worth it.
//
// The radio is used only for:
//   fan/features  an offload (step 3), answered on fan/verdict
//   fan/alert     the fan's state changed (after ALERT_AGREE windows agree)
//   fan/summary   one small summary every N windows
// Every window is printed on USB Serial (the local log), never sent over WiFi.
//
// Serial / MQTT commands:
//   r  record mode     x  run mode
//   g  start/stop recording      l0..l4  pick the fault label (record mode)
//   v1..v4  pick the version     t0.80   v3 fixed threshold     s60  summary every 60 windows
//   ?  print status

#include <Preferences.h>
#include "fan_config.h"
#include "sensors.h"
#include "fan_features.h"
#include "model_step1.h"
#include "model_step2.h"
#include "policy.h"
#include "net.h"

enum Mode { MODE_RECORD = 0, MODE_RUN = 1 };

static Preferences prefs;
static int mode = MODE_RECORD;
static int version = DEFAULT_VERSION;
static float threshold = DEFAULT_THRESHOLD;
static int summaryEvery = DEFAULT_SUMMARY_EVERY;
static int label = 0;
static bool recording = false;
static uint32_t winId = 0;
static float feat[N_FEAT];

// ---------- alert and summary state ----------
static int alertPublished = -1, alertCandidate = -1, alertCount = 0;
static uint32_t sumFirst = 1;
static int sumN = 0, sumSteps[3] = {0, 0, 0}, sumCls[N_LABELS] = {0}, sumFails = 0, sumMsgs = 0;
static double sumMJ = 0;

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
  prefs.putInt("sum", summaryEvery);
}

static void resetSummary() {
  sumFirst = winId + 1;
  sumN = sumFails = sumMsgs = 0;
  sumMJ = 0;
  for (int i = 0; i < 3; i++) sumSteps[i] = 0;
  for (int i = 0; i < N_LABELS; i++) sumCls[i] = 0;
}

// One small message: first,last,version,n,step1,step2,step3,n_normal..n_off,mJ,fails,msgs
static void sendSummary() {
  if (sumN == 0) return;
  char msg[160];
  int k = snprintf(msg, sizeof(msg), "%lu,%lu,%d,%d,%d,%d,%d", (unsigned long)sumFirst, (unsigned long)winId,
                   version, sumN, sumSteps[0], sumSteps[1], sumSteps[2]);
  for (int i = 0; i < N_LABELS; i++) k += snprintf(msg + k, sizeof(msg) - k, ",%d", sumCls[i]);
  snprintf(msg + k, sizeof(msg) - k, ",%.0f,%d,%d", sumMJ, sumFails, sumMsgs + 1);
  netPublish("fan/summary", msg);
  resetSummary();
}

// Sends fan/alert only when the fan's state really changed. Returns true if a message went out.
static bool checkAlert(int cls, float conf) {
  if (cls < 0) return false;
  if (cls == alertCandidate) alertCount++;
  else { alertCandidate = cls; alertCount = 1; }
  if (alertCount >= ALERT_AGREE && cls != alertPublished) {
    alertPublished = cls;
    char msg[48];
    snprintf(msg, sizeof(msg), "%lu,%d,%.3f", (unsigned long)winId, cls, conf);
    netPublish("fan/alert", msg);
    return true;
  }
  return false;
}

static void printStatus() {
  Serial.printf("STATUS mode=%s version=%d threshold=%.2f summary=%d label=%s recording=%d mpu=%d ina=%d models=%d/%d policy=%d\n",
                mode == MODE_RUN ? "run" : "record", version, threshold, summaryEvery, LABELS[label], recording,
                mpuOk, inaOk, MODEL1_READY, MODEL2_READY, POLICY_READY);
}

static void handleCommand(const char *cmd) {
  while (*cmd == ' ') cmd++;
  if (!*cmd) return;
  switch (cmd[0]) {
    case 'r': mode = MODE_RECORD; recording = false; saveSettings(); leds(0, 0, 0); break;
    case 'x': mode = MODE_RUN; recording = false; saveSettings(); leds(0, 0, 0); wifiBegin(); break;
    case 'g': recording = !recording; break;
    case 'l': { int v = atoi(cmd + 1); if (v >= 0 && v < N_LABELS) label = v; } break;
    case 'v': { int v = atoi(cmd + 1); if (v >= 1 && v <= 4) { sendSummary(); version = v; saveSettings(); } } break;
    case 't': { float v = atof(cmd + 1); if (v > 0 && v <= 1) { threshold = v; saveSettings(); } } break;
    case 's': { int v = atoi(cmd + 1); if (v >= 1 && v <= 1000) { summaryEvery = v; saveSettings(); } } break;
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
      sendSummary();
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
  summaryEvery = prefs.getInt("sum", DEFAULT_SUMMARY_EVERY);

  sensorsBegin();
  Serial.println("\n=== Learn to Offload: fan monitor (edge node) ===");
  if (!mpuOk) Serial.println("ERROR: MPU6050 not found at 0x68. Check VCC, GND, SDA (GPIO 8), SCL (GPIO 9).");
  if (!inaOk) Serial.println("Note: INA219 not found at 0x40. Fine for now, energy will show as nan.");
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

  int cls = -1, step = 1, msgs = 0;
  float conf = 0, second = 0, pw1 = NAN, pw2 = NAN;
  bool fail = false;

  if (version == 2) {                                   // laptop only
    step = 3;
    msgs++;
    fail = !offload(winId, feat, N_ACC_FEAT, cls, conf);
  } else {
    cls = model1_predict(feat, &conf, &second);
    float conf1 = conf;
    bool climb1;
    if (version == 1) climb1 = false;
    else if (version == 3 || !POLICY_READY) climb1 = conf < threshold;
    else { pw1 = gate1_pwrong(conf, conf - second, feat); climb1 = pw1 > CUT1; }

    if (climb1) {                                       // step 2: wake the mic
      micOn(); captureMic(); micOff();
      micFeatures(feat + N_ACC_FEAT);
      float c2conf, c2second;
      int c2 = model2_predict(feat, &c2conf, &c2second);
      cls = c2; conf = c2conf; step = 2;
      bool climb2;
      if (version == 3 || !POLICY_READY) climb2 = c2conf < threshold;
      else { pw2 = gate2_pwrong(c2conf, c2conf - c2second, conf1, feat); climb2 = pw2 > CUT2; }

      if (climb2) {                                     // step 3: ask the laptop
        msgs++;
        int c3; float cf3;
        if (offload(winId, feat, N_FEAT, c3, cf3)) { cls = c3; conf = cf3; step = 3; }
        else fail = true;
      }
    }
  }

  if (checkAlert(cls, conf)) msgs++;

  uint32_t ms = millis() - t0;
  float mA = inaAvg();
  float mJ = mA * 5.0f * ms / 1000.0f;                  // nan if the INA219 isn't wired

  sumN++;
  sumSteps[step - 1]++;
  if (cls >= 0 && cls < N_LABELS) sumCls[cls]++;
  sumFails += fail;
  sumMsgs += msgs;
  sumMJ += mJ;
  if (sumN >= summaryEvery) { sendSummary(); msgs++; }

  bool alert = (cls > 0);
  leds(alert, step < 3 && cls >= 0, step == 3 && !fail);
  if (alert) beep(1, 40);

  // The local log: printed on USB, never sent over WiFi.
  const char *name = (cls >= 0 && cls < N_LABELS) ? LABELS[cls] : "unknown";
  Serial.printf("#%lu v%d step %d  %-11s conf %.2f  pwrong %.2f/%.2f  %.1f mA  %lu ms  radio %d%s\n",
                (unsigned long)winId, version, step, name, conf, pw1, pw2, mA, (unsigned long)ms, msgs,
                fail ? "  (laptop didn't answer)" : "");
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
