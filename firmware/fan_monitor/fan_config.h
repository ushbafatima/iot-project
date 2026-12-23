#pragma once
// =============================================================
//  CHANGE THESE 3 LINES BEFORE YOU UPLOAD
// =============================================================
#define WIFI_SSID  "YourHotspotName"   // phone hotspot, 2.4 GHz
#define WIFI_PASS  "YourHotspotPassword"
#define MQTT_HOST  "192.168.0.10"       // the laptop's IP. Windows: ipconfig (Wi-Fi IPv4). Mac: ipconfig getifaddr en0
#define MQTT_PORT  1883

// =============================================================
//  Pins (ESP32 S3 N16R8)
//  Sensors on the left pin row, LEDs and buzzer on the right row.
//  Never use 35, 36, 37: the N16R8's PSRAM uses them.
// =============================================================
#define PIN_SDA        8
#define PIN_SCL        9
#define PIN_MIC_OUT    4    // ADC1, keeps working with WiFi on
#define PIN_MIC_PWR    5    // powers the MAX4466 (see MIC_ALWAYS_ON)
#define PIN_LED_RED    39   // alert, and "recording" in record mode
#define PIN_LED_GREEN  40   // decided on the board
#define PIN_LED_CLEAR  41   // asked the laptop
#define PIN_BUZZER     42
#define BUZZER_HZ      2700 // our buzzer is passive: it needs a tone, a steady HIGH only clicks
// Buttons are optional: an empty pin reads "not pressed" (pull-up on).
// Same jobs by typing: g = start/stop recording, l0..l4 = label, v1..v5 = version.
#define PIN_BTN_REC    15   // record mode: start/stop recording
#define PIN_BTN_LABEL  16   // record mode: next fault label. run mode: next version

// =============================================================
//  Sampling
// =============================================================
#define ACC_HZ  1000        // MPU6050 reads per second
#define ACC_N   1000        // 1 second window
#define MIC_HZ  4000        // mic samples per second
#define MIC_N   1000        // 0.25 s of sound (step 2)

// Mic power. Measured on the board (firmware/tests/mic_warmup_test): after power on the MAX4466
// output sits at 3.3 V for about 200 ms and settles at 1.6 V after about 275 ms.
// The mic itself draws about 0.03 mA, so keeping it on costs far less than keeping the S3
// awake 300 ms for every mic step. 1 = always on (no wait). 0 = on only for step 2, then wait.
#define MIC_ALWAYS_ON   1
#define MIC_WARMUP_MS   350       // only used when MIC_ALWAYS_ON is 0 (275 ms measured + margin)
#define RADIO_SETTLE_MS 200       // radio kept awake this long before the mic listens (see net.h)

// =============================================================
//  Labels (keep the same order in laptop/common.py)
// =============================================================
#define N_LABELS 5
static const char *LABELS[N_LABELS] = {"normal", "imbalance", "obstruction", "blocked", "off"};

// Version 1: vibration only, never climbs
// Version 2: every window's 12 vibration numbers go to the laptop (rf12)
// Version 3: vibration, then the laptop (12 numbers, rf12) if tree 1 conf < t. No mic
// Version 4: full ladder. tree 1; if conf < t: mic + tree 2; if conf2 < u: laptop (16 numbers, rf16)
// Version 5: same code as version 4, with the 2 LEARNED numbers from thresholds.h
#define DEFAULT_VERSION  5
#define DEFAULT_T        0.80f    // rule 1, fixed (v3, v4): when to listen
#define DEFAULT_U        0.80f    // rule 2, fixed (v4): when to ask the laptop

// The radio is only used for: offloads, an alert when the fan's state changes,
// and one small summary every SUMMARY_EVERY windows. Nothing is sent per window.
#define DEFAULT_SUMMARY_EVERY 60
#define ALERT_AGREE           3     // windows in a row that must agree before an alert

// Measure mode (command m): 4 step measurements with the INA219
#define MEASURE_RUNS    20        // windows, mic steps and round trips per measurement
#define MEASURE_IDLE_S  20        // seconds of idle with WiFi on
