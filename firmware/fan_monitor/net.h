#pragma once
#include <WiFi.h>
#include <PubSubClient.h>
#include "fan_config.h"
#include "sensors.h"

static WiFiClient wifiClient;
static PubSubClient mqtt(wifiClient);
static bool wifiStarted = false;
static uint32_t lastWifiTry = 0;

// Filled by the callback when the laptop answers.
static volatile bool verdictReady = false;
static uint32_t verdictId = 0;
static int verdictCls = -1;
static float verdictConf = 0;

// Commands that arrive on fan/cmd are handled in the main sketch.
static void handleCommand(const char *cmd);

static void onMqtt(char *topic, byte *payload, unsigned int len) {
  char buf[64];
  if (len > sizeof(buf) - 1) len = sizeof(buf) - 1;
  memcpy(buf, payload, len);
  buf[len] = 0;
  if (strcmp(topic, "fan/verdict") == 0) {
    unsigned long id;
    int c;
    float cf;
    if (sscanf(buf, "%lu,%d,%f", &id, &c, &cf) == 3) {
      verdictId = id;
      verdictCls = c;
      verdictConf = cf;
      verdictReady = true;
    }
  } else if (strcmp(topic, "fan/cmd") == 0) {
    handleCommand(buf);
  }
}

// The radio's wake-ups during modem sleep put noise on the mic, so it stays awake
// for the 0.25 s the mic listens (measured: mic p2p 1.1-2.3 V of noise -> 0.3 V).
static void radioAwake(bool on) {
  if (!wifiStarted) return;
  WiFi.setSleep(!on);
  if (on) delay(RADIO_SETTLE_MS);           // let the last wake-up pass before listening
}

static void wifiBegin() {
  if (wifiStarted) return;
  wifiStarted = true;
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(true);                       // modem sleep between offloads
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.printf("WiFi: connecting to %s", WIFI_SSID);
  for (int i = 0; i < 30 && WiFi.status() != WL_CONNECTED; i++) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED)
    Serial.printf("WiFi: connected, S3 IP %s\n", WiFi.localIP().toString().c_str());
  else
    Serial.println("WiFi: not connected yet, will keep trying");
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setCallback(onMqtt);
  mqtt.setBufferSize(512);
  lastWifiTry = millis();
}

static bool mqttEnsure() {
  if (!wifiStarted) wifiBegin();
  if (WiFi.status() != WL_CONNECTED) {
    if (millis() - lastWifiTry > 10000) {
      lastWifiTry = millis();
      WiFi.reconnect();
    }
    return false;
  }
  if (mqtt.connected()) return true;
  char id[32];
  snprintf(id, sizeof(id), "fan-%08lx", (unsigned long)(ESP.getEfuseMac() & 0xffffffff));
  if (mqtt.connect(id)) {
    mqtt.subscribe("fan/verdict");
    mqtt.subscribe("fan/cmd");
    Serial.println("MQTT: connected to the laptop");
    return true;
  }
  Serial.printf("MQTT: can't reach %s:%d (state %d)\n", MQTT_HOST, MQTT_PORT, mqtt.state());
  return false;
}

static void netLoop() {
  if (wifiStarted && mqtt.connected()) mqtt.loop();
}

// Sends n summary numbers to the laptop and waits up to 2 s for the answer.
static bool offload(uint32_t id, const float *f, int n, int &cls, float &conf) {
  if (!mqttEnsure()) return false;
  char msg[400];
  int k = snprintf(msg, sizeof(msg), "%lu,%d", (unsigned long)id, n);
  for (int i = 0; i < n && k < (int)sizeof(msg) - 20; i++)
    k += snprintf(msg + k, sizeof(msg) - k, ",%.6g", f[i]);
  verdictReady = false;
  inaTick();
  if (!mqtt.publish("fan/features", msg)) return false;
  uint32_t t0 = millis();
  while (millis() - t0 < 2000) {
    mqtt.loop();
    inaTick();
    if (verdictReady && verdictId == id) {
      cls = verdictCls;
      conf = verdictConf;
      return true;
    }
    delay(5);
  }
  return false;
}

// Sends one small message (alert or summary). Returns true if it went out.
// retain: the broker keeps the last one and hands it to anyone who connects later
// (used for alerts, so a dashboard opened later still shows the fan's state).
static bool netPublish(const char *topic, const char *msg, bool retain = false) {
  if (!mqttEnsure()) return false;
  return mqtt.publish(topic, msg, retain);
}
