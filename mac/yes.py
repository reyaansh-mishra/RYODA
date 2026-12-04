import serial, struct, wave
s = serial.Serial()
s.port = "/dev/cu.usbmodem14101"; s.baudrate = 115200; s.timeout = 1
s.dtr = False; s.rts = False
s.open(); s.reset_input_buffer()
pcm = bytearray(); import time; t0 = time.time()
while time.time() - t0 < 5:
    if s.read(1) != b"\xAA": continue
    typ, seq, ln = struct.unpack("<BBH", s.read(4))
    if typ != 1 or ln != 640: continue
    pcm += s.read(640)
w = wave.open("hello.wav", "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
w.writeframes(bytes(pcm)); w.close()
peaks = [max(abs(v) for v in struct.unpack("<320h", pcm[i:i+640])) for i in range(0, len(pcm)-639, 640)]
print(peaks)
