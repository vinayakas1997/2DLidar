import serial
import time

# ----------------------------------------
# STEP 1: Open the serial port
# ----------------------------------------
ser = serial.Serial(
    port='COM3',        # change this to your COM port number
    baudrate=230400,    # LD19 always uses 230400 baud rate
    timeout=1
)

print("Connected! Reading raw data from LD19...")
print("Press Ctrl+C to stop\n")

# ----------------------------------------
# STEP 2: Read and print raw bytes
# ----------------------------------------
try:
    while True:
        # read 100 bytes at a time
        raw = ser.read(100)
        
        if raw:
            # print as HEX so you can see the actual bytes
            print("HEX :", raw.hex())
            
            # print as decimal numbers
            print("DEC :", list(raw))
            
            print("-" * 60)
            time.sleep(0.1)

except KeyboardInterrupt:
    print("\nStopped.")
    ser.close()