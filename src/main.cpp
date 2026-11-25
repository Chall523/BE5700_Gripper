
#include <Arduino.h>
#include <Servo.h>

// Three servos
Servo liftServo;
Servo gripperServo;
Servo rotationServo;

// Arduino pins
const int liftPin = 9;
const int gripperPin = 5;
const int rotationPin = 10;

// Rotation servo angles
const int rotationStart = 90;
const int rotationTarget = 100;

// Lift servo angles
const int liftDown = 90;
const int liftUp = 160;

// Gripper servo angles
const int gripperClosed = 0;
const int gripperOpen = 180;

// Movement speeds
const int rotationDelay = 15;
const int liftDelay = 35;
const int gripperDelay = 10;

// Move a servo gradually in either direction
void moveServo(Servo &motor, int start, int target, int moveDelay) {
  int step = (target > start) ? 1 : -1;

  for (int angle = start; angle != target; angle += step) {
    motor.write(angle);
    delay(moveDelay);
  }

  motor.write(target);
}

void setup() {
  Serial.begin(9600);

  // Attach motors
  liftServo.attach(liftPin);
  gripperServo.attach(gripperPin);
  rotationServo.attach(rotationPin);

  // Initial positions
  rotationServo.write(rotationStart);
  liftServo.write(liftDown);
  gripperServo.write(gripperClosed);

  delay(2000);

  // STEP 1: Rotate the base slightly
  Serial.println("Rotating base");

  moveServo(rotationServo, rotationStart,
            rotationTarget, rotationDelay);

  delay(1000);

  // STEP 2: Raise the arm
  Serial.println("Raising arm");

  moveServo(liftServo, liftDown, liftUp, liftDelay);

  delay(1000);

  // STEP 3: Lower the arm
  Serial.println("Lowering arm");

  moveServo(liftServo, liftUp, liftDown, liftDelay);

  delay(1000);

  // STEP 4: Open gripper
  Serial.println("Opening gripper");

  moveServo(gripperServo, gripperClosed,
            gripperOpen, gripperDelay);

  delay(1000);

  // STEP 5: Close gripper around ball
  Serial.println("Closing gripper");

  moveServo(gripperServo, gripperOpen,
            gripperClosed, gripperDelay);

  Serial.println("Pickup sequence complete");
}

void loop() {
  // Hold final positions without repeating
}
