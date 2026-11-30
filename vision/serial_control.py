
import serial
import time

# Arduino serial settings
PORT = "COM5"
BAUD_RATE = 9600


def main():

    with serial.Serial(
        PORT, BAUD_RATE, timeout=2
    ) as arduino:

        # Arduino Uno resets when serial connects
        time.sleep(3)
        arduino.reset_input_buffer()

        # Verify communication
        arduino.write(b"PING\n")

        response = arduino.readline().decode().strip()

        if response != "PONG":
            print("Arduino communication failed:", response)
            return

        print("Arduino connected successfully")
        print()
        print("COMMANDS")
        print("ARM G = Enable gripper")
        print("ARM L = Enable lift")
        print("ARM R = Enable rotation")
        print()
        print("G -1 = Gripper decreases by 1 degree")
        print("G 1  = Gripper increases by 1 degree")
        print("L 5  = Raise lift by 5 degrees")
        print("L -5 = Lower lift by 5 degrees")
        print("R 5  = Rotate by 5 degrees")
        print("R -5 = Rotate back by 5 degrees")
        print()
        print("STATUS = Show commanded angles")
        print("Q = Quit")
        print()

        while True:

            command = input("Command: ").strip().upper()

            if command == "Q":
                break

            if not command:
                continue

            # Send command to Arduino
            arduino.write(
                (command + "\n").encode()
            )

            # Read Arduino response
            response = (
                arduino.readline()
                .decode(errors="replace")
                .strip()
            )

            if response:
                print(response)
            else:
                print("No response. Stop and check connection.")
                break


if __name__ == "__main__":
    main()
