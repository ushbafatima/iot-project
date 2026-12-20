#pragma once
// =============================================================
//  CHANGE THESE 3 LINES BEFORE YOU UPLOAD
// =============================================================
#define WIFI_SSID  "YourHotspotName"   // phone hotspot, 2.4 GHz
#define WIFI_PASS  "YourHotspotPassword"
#define MQTT_HOST  "172.20.10.2"       // your Mac's IP: run  ipconfig getifaddr en0
#define MQTT_PORT  1883

// =============================================================
//  Pins (ESP32 S3 N16R8, all on the left pin row)
// =============================================================
#define PIN_SDA        8
#define PIN_SCL        9
#define PIN_MIC_OUT    4    // ADC1, keeps working with WiFi on
#define PIN_MIC_PWR    5    // powers the MAX4466 only when needed
#define PIN_LED_RED    10   // alert, and "recording" in record mode
#define PIN_LED_GREEN  11   // decided on the board
#define PIN_LED_CLEAR  12   // asked the laptop
#define PIN_BUZZER     13
#define PIN_BTN_REC    15   // record mode: start/stop recording
#define PIN_BTN_LABEL  16   // record mode: next fault label. run mode: next version

// =============================================================
//  Sampling
// =============================================================
#define ACC_HZ  1000        // MPU6050 reads per second
#define ACC_N   1000        // 1 second window
#define MIC_HZ  4000        // mic samples per second
#define MIC_N   4000        // 1 second of sound

// =============================================================
//  Labels (keep the same order in laptop/common.py)
// =============================================================
#define N_LABELS 5
static const char *LABELS[N_LABELS] = {"normal", "imbalance", "obstruction", "blocked", "off"};

// Version 1: edge only (tree 1 always decides)
// Version 2: cloud only (every window goes to the laptop)
// Version 3: tree 1, then laptop if unsure
// Version 4: full ladder: tree 1, then mic + tree 2, then laptop
#define DEFAULT_VERSION    4
#define DEFAULT_THRESHOLD  0.80f
