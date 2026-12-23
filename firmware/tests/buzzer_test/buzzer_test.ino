// Buzzer test for the ESP32 S3 (GPIO 42). Wiring: buzzer + -> GPIO 42, buzzer - -> GND.
// Plays a 2.7 kHz tone for 1 s, then 1 s quiet, again and again.
// A PASSIVE buzzer only sounds with a tone like this; a steady HIGH just clicks once.

const int BUZZER = 42;

void setup() {
  Serial.begin(115200);
}

void loop() {
  Serial.println("tone on");
  tone(BUZZER, 2700);
  delay(1000);
  noTone(BUZZER);
  Serial.println("quiet");
  delay(1000);
}
