// Learn to Offload: fan health monitor on an ESP32 S3 (the edge node)
//
// Record mode: streams 16 summary numbers per window over USB for record.py (training data).
// Run mode:    the help ladder. 1 vibration (tree 1) -> 2 mic, 0.25 s (tree 2) -> 3 laptop (Random Forest).
//   v1  vibration only, never climbs
//   v2  every window's 12 vibration numbers go to the laptop (rf12)
//   v3  vibration, then the laptop (12 numbers) if tree 1 conf < t. No mic
//   v4  full ladder: tree 1; if conf < t -> mic + tree 2; if conf2 < u -> laptop (16 numbers)
//   v5  same as v4, with the 2 LEARNED numbers LEARNED_T and LEARNED_U from thresholds.h
// Measure mode (m): 4 step measurements with the INA219, printed on Serial, then back to the last mode.
//
// The radio is used only for:
//   fan/features  an offload (step 3), answered on fan/verdict
//   fan/alert     the decided state changed (after ALERT_AGREE windows agree): id,cls,conf,step
//   fan/summary   every N windows: first,last,version,n,step1,step2,step3,n_normal,n_imbalance,
//                 n_obstruction,n_blocked,n_off,fails,msgs,avg_mA,avg_ms
// Every window is printed on USB Serial (the local log), never sent over WiFi.
//
// Serial / MQTT commands:
//   r  record mode     x  run mode     m  measure     ?  print status
//   d  demo printout on/off: every window's numbers and each step's answer, on USB only
//   g  start/stop recording      l0..l4  pick the fault label (record mode)
//   v1..v5  pick the version
//   t0.80   rule 1, when to listen (v3: when to ask the laptop)    u0.80  rule 2, when to ask the laptop (v4)
//   s60     summary every 60 windows

#include <Preferences.h>
#include <Ticker.h>
#include "fan_config.h"
#include "sensors.h"
#include "fan_features.h"
#include "model_step1.h"
#include "model_step2.h"
#include "thresholds.h"
#include "net.h"

// 0.25 s of sound, with the radio kept quiet (see radioAwake in net.h)
static void listenMic() { radioAwake(true); micOn(); captureMic(); micOff(); radioAwake(false); }

enum Mode { MODE_RECORD = 0, MODE_RUN = 1 };

static Preferences prefs;
static int mode = MODE_RECORD;
static int version = DEFAULT_VERSION;
static float ruleT = DEFAULT_T;          // fixed rule 1 (v3, v4)
static float ruleU = DEFAULT_U;          // fixed rule 2 (v4)
static int summaryEvery = DEFAULT_SUMMARY_EVERY;
static int label = 0;
static bool recording = false;
static volatile bool measureRequested = false;
static bool demo = false;                // command d: print every step of every window (for a demo)
static uint32_t winId = 0;
static float feat[N_FEAT];

// ---------- alert and summary state ----------
static int alertPublished = -1, alertCandidate = -1, alertCount = 0;
static uint32_t sumFirst = 1;
static int sumN = 0, sumSteps[3] = {0, 0, 0}, sumCls[N_LABELS] = {0}, sumFails = 0, sumMsgs = 0;
static double sumQ = 0, sumMs = 0;       // mA x ms and ms, for the time weighted average current

// ---------- buttons (interrupts, so presses are never missed) ----------
static volatile bool btnRecHit = false, btnLabelHit = false;
static volatile uint32_t btnRecT = 0, btnLabelT = 0;
void IRAM_ATTR isrRec()   { uint32_t t = millis(); if (t - btnRecT > 250)   { btnRecT = t;   btnRecHit = true; } }
void IRAM_ATTR isrLabel() { uint32_t t = millis(); if (t - btnLabelT > 250) { btnLabelT = t; btnLabelHit = true; } }

// Red blinks while the board suspects a change that 3 windows haven't confirmed yet.
// Only the light: the alert rule (checkAlert) is unchanged.
static Ticker redBlink;
static void redToggle() { digitalWrite(PIN_LED_RED, !digitalRead(PIN_LED_RED)); }
static void redSuspect(bool on) {
  if (on && !redBlink.active()) redBlink.attach_ms(150, redToggle);
  if (!on) redBlink.detach();
}

static void leds(bool r, bool g, bool c) {
  redSuspect(false);
  digitalWrite(PIN_LED_RED, r);
  digitalWrite(PIN_LED_GREEN, g);
  digitalWrite(PIN_LED_CLEAR, c);
}

static void beep(int times, int ms = 70) {
  for (int i = 0; i < times; i++) {
    tone(PIN_BUZZER, BUZZER_HZ); delay(ms);   // a tone works for passive AND active buzzers
    noTone(PIN_BUZZER);          delay(ms);
  }
}

static void saveSettings() {
  prefs.putInt("mode", mode);
  prefs.putInt("ver", version);
  prefs.putFloat("thr", ruleT);
  prefs.putFloat("thu", ruleU);
  prefs.putInt("sum", summaryEvery);
}

static void resetSummary() {
  sumFirst = winId + 1;
  sumN = sumFails = sumMsgs = 0;
  sumQ = sumMs = 0;
  for (int i = 0; i < 3; i++) sumSteps[i] = 0;
  for (int i = 0; i < N_LABELS; i++) sumCls[i] = 0;
}

// first,last,version,n,step1,step2,step3,n_normal,n_imbalance,n_obstruction,n_blocked,n_off,fails,msgs,avg_mA,avg_ms
// avg_mA is time weighted, so energy per window (mJ) = avg_mA x 5 V x avg_ms / 1000. nan without the INA219.
static void sendSummary() {
  if (sumN == 0) return;
  char msg[192];
  int k = snprintf(msg, sizeof(msg), "%lu,%lu,%d,%d,%d,%d,%d", (unsigned long)sumFirst, (unsigned long)winId,
                   version, sumN, sumSteps[0], sumSteps[1], sumSteps[2]);
  for (int i = 0; i < N_LABELS; i++) k += snprintf(msg + k, sizeof(msg) - k, ",%d", sumCls[i]);
  float avgMa = sumMs > 0 ? (float)(sumQ / sumMs) : NAN;
  snprintf(msg + k, sizeof(msg) - k, ",%d,%d,%.2f,%.0f", sumFails, sumMsgs + 1, avgMa, sumMs / sumN);
  bool sent = netPublish("fan/summary", msg, true);   // retained: a page opened later still gets the last one
  Serial.printf("SUMMARY windows %lu-%lu  v%d  steps 1/2/3: %d/%d/%d  normal %d imbalance %d obstruction %d "
                "blocked %d off %d  no answer %d  radio %d  %.1f mA  %.0f ms  [%s]\n",
                (unsigned long)sumFirst, (unsigned long)winId, version, sumSteps[0], sumSteps[1], sumSteps[2],
                sumCls[0], sumCls[1], sumCls[2], sumCls[3], sumCls[4], sumFails, sumMsgs + 1, avgMa,
                sumMs / sumN, sent ? "sent to laptop" : "laptop not connected");
  resetSummary();
}

// Sends fan/alert only when the decided state really changed. Returns true if a message went out.
static bool checkAlert(int cls, float conf, int step) {
  if (cls < 0) return false;
  if (cls == alertCandidate) alertCount++;
  else { alertCandidate = cls; alertCount = 1; }
  if (alertCount >= ALERT_AGREE && cls != alertPublished) {
    alertPublished = cls;
    char msg[48];
    snprintf(msg, sizeof(msg), "%lu,%d,%.3f,%d", (unsigned long)winId, cls, conf, step);
    redSuspect(false);
    digitalWrite(PIN_LED_RED, cls > 0);                 // light first, so light and beeps change together
    beep(cls > 0 ? 3 : 1, 250);                         // the alarm: 3 beeps = fault, 1 beep = back to normal
    bool sent = netPublish("fan/alert", msg, true);    // retained: a dashboard opened later sees the state
    Serial.printf("ALERT window %lu: fan is now %s (conf %.2f, step %d, %d windows agreed)  [%s]\n",
                  (unsigned long)winId, cls < N_LABELS ? LABELS[cls] : "?", conf, step, ALERT_AGREE,
                  sent ? "sent to laptop" : "laptop not connected");
    return true;
  }
  return false;
}

static void printStatus() {
  Serial.printf("STATUS mode=%s version=%d t=%.2f u=%.2f learned_t=%.2f learned_u=%.2f summary=%d label=%s "
                "recording=%d demo=%d mpu=%d ina=%d models=%d/%d\n",
                mode == MODE_RUN ? "run" : "record", version, ruleT, ruleU, LEARNED_T, LEARNED_U, summaryEvery,
                LABELS[label], recording, demo, mpuOk, inaOk, MODEL1_READY, MODEL2_READY);
}

static void handleCommand(const char *cmd) {
  while (*cmd == ' ') cmd++;
  if (!*cmd) return;
  switch (cmd[0]) {
    case 'r': mode = MODE_RECORD; recording = false; saveSettings(); leds(0, 0, 0); wifiBegin(); break;
    case 'x': mode = MODE_RUN; recording = false; saveSettings(); leds(0, 0, 0); wifiBegin(); break;
    case 'm': measureRequested = true; Serial.println("Measure mode: starts after this window"); break;
    case 'g': recording = !recording; beep(recording ? 1 : 2); break;   // same beeps as button 1
    case 'd': demo = !demo; break;
    case 'l': { int v = atoi(cmd + 1); if (v >= 0 && v < N_LABELS) label = v; } break;
    case 'v': { int v = atoi(cmd + 1); if (v >= 1 && v <= 5) { sendSummary(); version = v; saveSettings(); } } break;
    case 't': { float v = atof(cmd + 1); if (v >= 0 && v <= 1.01f) { ruleT = v; saveSettings(); } } break;
    case 'u': { float v = atof(cmd + 1); if (v >= 0 && v <= 1.01f) { ruleU = v; saveSettings(); } } break;
    case 's': { int v = atoi(cmd + 1); if (v >= 1 && v <= 1000) { sendSummary(); summaryEvery = v; saveSettings(); } } break;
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
      version = version % 5 + 1;
      saveSettings();
      beep(version, 50);                   // beeps = version number
    }
    printStatus();
  }
}

void setup() {
  Serial.begin(115200);
  Serial.setTxTimeoutMs(0);   // if nothing on the laptop reads the USB, drop prints instead of waiting (it made each window ~3.6 s)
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
  if (version < 1 || version > 5) version = DEFAULT_VERSION;
  ruleT = prefs.getFloat("thr", DEFAULT_T);
  ruleU = prefs.getFloat("thu", DEFAULT_U);
  summaryEvery = prefs.getInt("sum", DEFAULT_SUMMARY_EVERY);

  sensorsBegin();
  Serial.println("\n=== Learn to Offload: fan monitor (edge node) ===");
  if (!mpuOk) Serial.println("ERROR: MPU6050 not found at 0x68. Check VCC, GND, SDA (GPIO 8), SCL (GPIO 9).");
  if (!inaOk) Serial.println("Note: INA219 not found at 0x40. Fine for now, energy will show as nan.");
  printStatus();
  wifiBegin();                    // also in record mode: recordings hear the radio like the demo does
}

static void recordWindow() {
  inaReset();
  captureAccel();
  accelFeatures(feat);
  listenMic();
  micFeatures(feat + N_ACC_FEAT);

  digitalWrite(PIN_LED_RED, recording);
  static bool blink = false;
  blink = !blink;
  digitalWrite(PIN_LED_GREEN, blink);                         // blinks once per window

  Serial.printf("D,%d,%d", recording ? 1 : 0, label);
  for (int i = 0; i < N_FEAT; i++) Serial.printf(",%.6g", feat[i]);
  Serial.println();
}

// ---------- demo printout (command d): every step of every window, on USB only ----------
static const char *FEAT_NAMES[N_FEAT] = {"sd_x", "sd_y", "sd_z", "p2p_x", "p2p_y", "p2p_z", "zcr_x", "zcr_y",
                                         "zcr_z", "mag_sd", "mag_p2p", "mag_jerk",
                                         "mic_rms", "mic_p2p", "mic_zcr", "mic_diff"};
static void demoNumbers(const char *title, int from, int n) {
  if (!demo) return;
  Serial.printf("  %s:", title);
  for (int i = from; i < from + n; i++) {
    if (i > from && (i - from) % 6 == 0) Serial.print("\n   ");
    Serial.printf("  %s %.4g", FEAT_NAMES[i], feat[i]);
  }
  Serial.println();
}
static void demoStep(const char *what, int cls, float conf, const char *next) {
  if (!demo) return;
  Serial.printf("  %-26s %-11s conf %.2f  -> %s\n", what, cls >= 0 && cls < N_LABELS ? LABELS[cls] : "no answer",
                conf, next);
}

static void runWindow() {
  uint32_t t0 = millis();
  inaReset();
  winId++;
  captureAccel();
  accelFeatures(feat);

  // v5 uses the learned rules, v3 and v4 the fixed ones
  const float t = (version == 5) ? LEARNED_T : ruleT;
  const float u = (version == 5) ? LEARNED_U : ruleU;
  int cls = -1, step = 1, msgs = 0;
  float conf = 0;
  bool fail = false;

  if (demo) Serial.printf("\n--- window %lu  (v%d, t %.2f, u %.2f)  failed reads %d ---\n", (unsigned long)winId, version, t, u, accFails);
  demoNumbers("vibration, 12 numbers", 0, N_ACC_FEAT);

  if (version == 2) {                                   // every window to the laptop, 12 numbers
    step = 3;
    msgs++;
    fail = !offload(winId, feat, N_ACC_FEAT, cls, conf);
    demoStep("step 3 laptop (12 numbers)", fail ? -1 : cls, conf, fail ? "no laptop, no answer" : "laptop decided");
  } else {
    cls = model1_predict(feat, &conf);
    bool climb = version >= 3 && conf < t;
    demoStep("step 1 tree 1 (vibration)", cls, conf,
             version == 1 ? "v1 never climbs, decided" : climb ? (version == 3 ? "unsure, ask laptop" : "unsure, listen")
                                                               : "sure, decided on the board");
    if (version == 3 && conf < t) {                     // straight to the laptop, 12 numbers, no mic
      msgs++;
      int c3; float cf3;
      if (offload(winId, feat, N_ACC_FEAT, c3, cf3)) { cls = c3; conf = cf3; step = 3; }
      else fail = true;
      demoStep("step 3 laptop (12 numbers)", fail ? -1 : c3, fail ? 0 : cf3,
               fail ? "no answer, keep tree 1" : "laptop decided");
    } else if (version >= 4 && conf < t) {              // step 2: wake the mic for 0.25 s
      listenMic();
      micFeatures(feat + N_ACC_FEAT);
      demoNumbers("mic, 4 numbers (0.25 s)", N_ACC_FEAT, N_MIC_FEAT);
      cls = model2_predict(feat, &conf);
      step = 2;
      demoStep("step 2 tree 2 (vib + mic)", cls, conf, conf < u ? "still unsure, ask laptop" : "sure, decided on the board");
      if (conf < u) {                                   // step 3: ask the laptop, 16 numbers
        msgs++;
        int c3; float cf3;
        if (offload(winId, feat, N_FEAT, c3, cf3)) { cls = c3; conf = cf3; step = 3; }
        else fail = true;
        demoStep("step 3 laptop (16 numbers)", fail ? -1 : c3, fail ? 0 : cf3,
                 fail ? "no answer, keep tree 2" : "laptop decided");
      }
    }
  }

  if (checkAlert(cls, conf, step)) msgs++;

  inaTick();
  uint32_t ms = millis() - t0;
  float mA = inaAvg();                                  // nan if the INA219 isn't wired

  sumN++;
  sumSteps[step - 1]++;
  if (cls >= 0 && cls < N_LABELS) sumCls[cls]++;
  sumFails += fail;
  sumMsgs += msgs;
  sumQ += (double)mA * ms;
  sumMs += ms;
  if (sumN >= summaryEvery) { sendSummary(); msgs++; }

  bool alert = (alertPublished > 0);                       // red follows the confirmed state, same moment as the beeps
  leds(alert, step < 3 && cls >= 0, step == 3 && !fail);   // red stays on while the fault lasts
  redSuspect(cls >= 0 && cls != alertPublished && alertPublished >= 0);  // blink: a change seen, not yet confirmed

  // The local log: printed on USB, never sent over WiFi.
  const char *name = (cls >= 0 && cls < N_LABELS) ? LABELS[cls] : "unknown";
  Serial.printf("#%lu v%d step %d  %-11s conf %.2f  t %.2f u %.2f  %.1f mA  %lu ms  radio %d%s\n",
                (unsigned long)winId, version, step, name, conf, t, u, mA, (unsigned long)ms, msgs,
                fail ? "  (laptop didn't answer)" : "");
}

// ---------- measure mode: the 4 step measurements ----------
// Each line: MEASURE <step> <what>: runs, average current (time weighted) and average time.
static void measureLine(char key, const char *what, int runs, double q, double ms, int fails) {
  Serial.printf("MEASURE %c %-22s runs %d  avg %.1f mA  avg %.0f ms", key, what, runs,
                ms > 0 ? q / ms : NAN, runs > 0 ? ms / runs : NAN);
  if (fails) Serial.printf("  (%d no answer)", fails);
  Serial.println();
}

static void runMeasure() {
  measureRequested = false;
  leds(0, 0, 0);
  Serial.println("\n=== Measure mode: fan on its own power, don't touch anything ===");
  if (!inaOk) Serial.println("Note: no INA219, current will show as nan.");
  wifiBegin();                                          // all 4 with WiFi on, like run mode
  mqttEnsure();

  double q = 0, tms = 0;
  float c;
  // (a) vibration only windows
  for (int i = 0; i < MEASURE_RUNS; i++) {
    inaReset();
    uint32_t t0 = micros();
    captureAccel(); accelFeatures(feat); model1_predict(feat, &c);
    inaTick();
    double ms = (micros() - t0) / 1000.0;
    q += (double)inaAvg() * ms; tms += ms;
    netLoop();
  }
  measureLine('a', "vibration window", MEASURE_RUNS, q, tms, 0);

  // (b) mic steps: warm up, 0.25 s of sound, tree 2
  q = tms = 0;
  for (int i = 0; i < MEASURE_RUNS; i++) {
    inaReset();
    uint32_t t0 = micros();
    listenMic(); micFeatures(feat + N_ACC_FEAT); model2_predict(feat, &c);
    inaTick();
    double ms = (micros() - t0) / 1000.0;
    q += (double)inaAvg() * ms; tms += ms;
    netLoop();
  }
  measureLine('b', "mic step", MEASURE_RUNS, q, tms, 0);

  // (c) laptop round trips with 16 numbers (fog_server.py must be running)
  q = tms = 0;
  int fails = 0;
  if (!mqttEnsure()) {
    Serial.println("MEASURE c laptop round trip      skipped: MQTT not connected");
  } else {
    for (int i = 0; i < MEASURE_RUNS; i++) {
      inaReset();
      uint32_t t0 = micros();
      int cls; float cf;
      if (!offload(900000UL + i, feat, N_FEAT, cls, cf)) fails++;
      inaTick();
      double ms = (micros() - t0) / 1000.0;
      q += (double)inaAvg() * ms; tms += ms;
      delay(200);
    }
    measureLine('c', "laptop round trip", MEASURE_RUNS, q, tms, fails);
  }

  // (d) idle with WiFi on
  inaReset();
  uint32_t t0 = millis();
  while (millis() - t0 < MEASURE_IDLE_S * 1000UL) {
    netLoop();
    inaTick();
    delay(10);
  }
  inaTick();
  double ms = millis() - t0;
  measureLine('d', "idle, WiFi on", 1, (double)inaAvg() * ms, ms, 0);
  Serial.println("=== Measure done. Back to the last mode ===\n");
  printStatus();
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
  if (measureRequested) { runMeasure(); return; }
  if (mode == MODE_RECORD) recordWindow();
  else runWindow();
}
