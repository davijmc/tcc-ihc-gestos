#define PIN_LED_RED   25
#define PIN_LED_GREEN 26
#define PIN_LED_BLUE  27

void definirCor(bool r, bool g, bool b) {
  digitalWrite(PIN_LED_RED, r ? HIGH : LOW);
  digitalWrite(PIN_LED_GREEN, g ? HIGH : LOW);
  digitalWrite(PIN_LED_BLUE, b ? HIGH : LOW);
}

void setup() {
  Serial.begin(115200);
  while (!Serial) {
    delay(10);
  }

  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_BLUE, OUTPUT);

  definirCor(false, false, false); // Inicia apagado
}

void loop() {
  if (Serial.available() > 0) {
    String comando = Serial.readStringUntil('\n');
    comando.trim();        // Remove '\r' e espaços extras
    comando.toLowerCase(); // Garante que "RED", "Red" ou "red" funcionem

    if (comando == "red") {
      definirCor(true, false, false);
    } 
    else if (comando == "green") {
      definirCor(false, true, false);
    } 
    else if (comando == "blue") {
      definirCor(false, false, true);
    } 
    else if (comando == "off") {
      definirCor(false, false, false);
    }
  }
}