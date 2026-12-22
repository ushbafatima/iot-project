// LED test for the ESP32 S3: red 39, green 40, clear 41 stay on. Buzzer (42) stays off.
// Wiring per LED: GPIO -> long leg, short leg -> 220 ohm -> GND.

const int LEDS[] = {39, 40, 41};

void setup() {
  Serial.begin(115200);
  for (int p : LEDS) { pinMode(p, OUTPUT); digitalWrite(p, HIGH); }
  pinMode(42, OUTPUT); digitalWrite(42, LOW);
}

void loop() {
  Serial.println("LEDs on: red 39, green 40, clear 41");
  delay(2000);
}
