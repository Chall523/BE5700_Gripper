#include <Arduino.h>
#include <Servo.h>

Servo base;
Servo shoulder;

// put function declarations here:
int myFunction(int, int);

void setup() {
  Serial.begin(9600);

  base.attach(3);
  shoulder.attach(9);

  base.write(90);
  shoulder.write(90);

  delay(2000);
  Serial.println("Starting test");
}

void loop() {
  // put your main code here, to run repeatedly:
  Serial.println("Testing base");
  base.write(200);
  delay(1000);

  base.write(90);
  delay(1000);

  shoulder.write(90);
  delay(1000);

  shoulder.write(200);
  delay(1000);
  
}

// put function definitions here:
int myFunction(int x, int y) {
  return x + y;
}