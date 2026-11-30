
#include <Arduino.h>
#include <Servo.h>
#include <stdio.h>

Servo liftServo;
Servo gripperServo;
Servo rotationServo;

// Motor pins
const int liftPin = 9;
const int gripperPin = 5;
const int rotationPin = 10;

// Current commanded angles
int liftAngle = 90;
int gripperAngle = 90;
int rotationAngle = 90;

// Temporary movement limits
// Expand gripper limits only after calibration
const int gripperMin = 70;
const int gripperMax = 110;

const int liftMin = 90;
const int liftMax = 160;

const int rotationMin = 90;
const int rotationMax = 100;

// Enable a motor only when requested
void armServo(Servo &motor, int pin, int angle) {
  if (motor.attached()) {
    Serial.println("ERR Already enabled");
    return;
  }

  motor.write(angle);
  motor.attach(pin);

  Serial.print("OK Enabled at ");
  Serial.println(angle);
}

// Move a motor by a small angle
void moveMotor(Servo &motor, int &currentAngle,
               int change, int minAngle, int maxAngle) {

  if (!motor.attached()) {
    Serial.println("ERR Motor not enabled");
    return;
  }

  // Limit each command to a small movement
  if (change < -5 || change > 5) {
    Serial.println("ERR Maximum step is 5 degrees");
    return;
  }

  int targetAngle = currentAngle + change;

  if (targetAngle < minAngle || targetAngle > maxAngle) {
    Serial.println("ERR Movement limit reached");
    return;
  }

  motor.write(targetAngle);
  currentAngle = targetAngle;

  Serial.print("OK Angle: ");
  Serial.println(currentAngle);
}

void setup() {
  Serial.begin(9600);
  Serial.setTimeout(100);

  // Motors remain disabled until requested
  Serial.println("READY");
}

void loop() {

  if (Serial.available() == 0) {
    return;
  }

  String command = Serial.readStringUntil('\n');
  command.trim();
  command.toUpperCase();

  // Check connection
  if (command == "PING") {
    Serial.println("PONG");
    return;
  }

  // Enable individual motors
  if (command == "ARM G") {
    armServo(gripperServo, gripperPin, gripperAngle);
    return;
  }

  if (command == "ARM L") {
    armServo(liftServo, liftPin, liftAngle);
    return;
  }

  if (command == "ARM R") {
    armServo(rotationServo, rotationPin, rotationAngle);
    return;
  }

  // Report commanded positions
  if (command == "STATUS") {
    Serial.print("G: ");
    Serial.print(gripperAngle);

    Serial.print(" | L: ");
    Serial.print(liftAngle);

    Serial.print(" | R: ");
    Serial.println(rotationAngle);
    return;
  }

  // Read movement command
  // Example: G -1 or L 5

  char motor;
  char extra;
  int change;

  if (sscanf(command.c_str(), " %c %d %c",
             &motor, &change, &extra) != 2) {
    Serial.println("ERR Invalid command");
    return;
  }

  // Gripper
  if (motor == 'G') {
    moveMotor(gripperServo, gripperAngle,
              change, gripperMin, gripperMax);
  }

  // Lift
  else if (motor == 'L') {
    moveMotor(liftServo, liftAngle,
              change, liftMin, liftMax);
  }

  // Rotation
  else if (motor == 'R') {
    moveMotor(rotationServo, rotationAngle,
              change, rotationMin, rotationMax);
  }

  else {
    Serial.println("ERR Unknown motor");
  }
}
