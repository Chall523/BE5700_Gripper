
#include <Arduino.h>
#include <Servo.h>

Servo liftServo;

const int servoPin = 9;
const int startAngle = 90;
const int targetAngle = 160;

const int moveDelay = 65;  // Time between each 1-degree step
const int cycles = 5;      // Number of up/down cycles

void setup() {
  liftServo.attach(servoPin);

  liftServo.write(startAngle);
  delay(1000);

  for (int i = 0; i < cycles; i++) {

    // Slowly move upward: 90 -> 160
    for (int angle = startAngle; angle <= targetAngle; angle++) {
      liftServo.write(angle);
      delay(moveDelay);
    }

    delay(1000);  // Hold at top for 1 second

    // Slowly move downward: 160 -> 90
    for (int angle = targetAngle; angle >= startAngle; angle--) {
      liftServo.write(angle);
      delay(moveDelay);
    }

    delay(1000);  // Hold at bottom for 1 second
  }
}

void loop() {
  // Stop cycling and hold at 90 degrees
}
