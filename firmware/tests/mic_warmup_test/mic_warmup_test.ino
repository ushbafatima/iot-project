// How long does the MAX4466 need after power on? (ESP32 S3, same pins as the fan monitor)
// Mic VCC -> GPIO 5 (power), OUT -> GPIO 4, GND -> GND.
// Every 6 s: mic off for 2 s, then on, and the average voltage every 25 ms for 1.5 s.
// The mic is settled when the volts stop changing (about 1.6 V). Then 2 s of sound: clap or talk.

const int MIC_OUT = 4, MIC_PWR = 5;

float avgVolts(int n) {                 // average of n quick reads, in volts
  long s = 0;
  for (int i = 0; i < n; i++) s += analogRead(MIC_OUT);
  return s * 3.3f / 4095.0f / n;
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  pinMode(MIC_PWR, OUTPUT);
  analogReadResolution(12);
  Serial.println("Mic warm-up test");
}

void loop() {
  digitalWrite(MIC_PWR, LOW);
  delay(2000);                          // fully off, like between fan monitor windows
  Serial.println("\n--- mic ON ---");
  uint32_t t0 = millis();
  digitalWrite(MIC_PWR, HIGH);
  while (millis() - t0 <= 1500) {
    uint32_t t = millis() - t0;
    Serial.printf("%5lu ms  %.3f V\n", (unsigned long)t, avgVolts(20));
    while (millis() - t0 < t + 25) {}
  }
  Serial.println("--- settled? now 2 s of sound: clap or talk ---");
  t0 = millis();
  while (millis() - t0 < 2000) {
    int lo = 4095, hi = 0;
    uint32_t w = millis();
    while (millis() - w < 100) { int v = analogRead(MIC_OUT); if (v < lo) lo = v; if (v > hi) hi = v; }
    int swing = hi - lo;
    Serial.printf("swing %4d  ", swing);
    for (int i = 0; i < swing / 40 && i < 50; i++) Serial.print('#');
    Serial.println();
  }
}
