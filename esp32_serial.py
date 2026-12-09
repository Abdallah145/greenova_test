"""GreenNova USB serial transport and repeat sorting control (one cycle at a time).

Wire protocol: newline-delimited JSON; sequence numbers are uint32.
This module does not require pyserial until a physical port is opened.
"""
import json
import math
import secrets
import time

CONFIDENCE_THRESHOLD = 0.80
VALID_MATERIALS = {"Plastic", "Metal", "Paper", "Other"}
STABLE_FRAMES = 5
STABLE_SECONDS = 0.35
ACK_TIMEOUT = 4.0
DONE_TIMEOUT = 12.0
LEGACY_WAIT = 6.0  # Five-second firmware timer + margin; not physical feedback.
CLOSE_SETTLE = 1.0  # Allow closing travel after software DONE; not physical feedback.


class SortCycle:
    def __init__(self, send, require_done=True, start_seq=None):
        self.send = send
        self.require_done = require_done
        self.seq = secrets.randbelow(2**31 - 2) + 1 if start_seq is None else start_seq
        self.active_seq = None
        self.state = "READY"
        self.status = "Ready | repeat mode enabled"
        self.label = None
        self.count = 0
        self.since = None
        self.deadline = None

    def _clear(self):
        self.label, self.count, self.since = None, 0, None

    def _ready(self, message):
        self.state, self.status = "READY", message
        self.active_seq, self.deadline = None, None
        self._clear()

    def fault(self, message):
        self.state = "FAULT"
        self.status = message + " | Stop and check hardware"
        self.deadline = None
        self._clear()
        print("FAULT:", self.status, flush=True)

    def _stable(self, label, now):
        if self.label == label:
            self.count += 1
        else:
            self.label, self.count, self.since = label, 1, now
        return now - self.since

    def tick(self, now):
        if self.deadline is None or now < self.deadline:
            return
        if self.state == "WAIT_ACK":
            self.fault("ACK timeout; execution unknown")
        elif self.state == "SORTING":
            if self.require_done:
                self.fault("DONE timeout; execution unknown")
            else:
                self._ready("Ready | repeat allowed (timer only)")
                print("Legacy hold elapsed; no physical completion confirmed.", flush=True)
        elif self.state == "CLOSING":
            self._ready("Ready | repeat allowed")

    def receive(self, response, now):
        if self.state not in {"WAIT_ACK", "SORTING"} or not isinstance(response, dict):
            return
        seq = response.get("seq")
        if type(seq) is not int or seq != self.active_seq:
            return
        status = response.get("status")
        if not isinstance(status, str):
            return
        status = status.upper()
        if status == "ACCEPTED" and self.state == "WAIT_ACK":
            self.state = "SORTING"
            self.deadline = now + (DONE_TIMEOUT if self.require_done else LEGACY_WAIT)
            self.status = "Sorting | waiting for DONE" if self.require_done else "Sorting | legacy 6s hold"
        elif status == "DONE":
            self.state = "CLOSING"
            self.status = "Closing | wait before next cycle"
            self.deadline = now + CLOSE_SETTLE
            self._clear()
            print("DONE received (software cycle, not door-position feedback).", flush=True)
        elif status in {"BUSY", "DUP", "REJECT", "TIMEOUT", "SEND_FAILED", "ERROR", "INVALID_FIELDS", "INVALID_JSON"}:
            self.fault(f"ESP32 returned {status}")

    def observe(self, label, confidence, now):
        self.tick(now)
        if self.state != "READY":
            return
        valid = math.isfinite(confidence) and CONFIDENCE_THRESHOLD <= confidence <= 1.0
        if not valid or label not in VALID_MATERIALS:
            self._clear()
            self.status = "Ready | no confident item"
            return
        elapsed = self._stable(label, now)
        self.status = f"Checking {label} | {min(self.count, STABLE_FRAMES)}/{STABLE_FRAMES}"
        if self.count < STABLE_FRAMES or elapsed < STABLE_SECONDS:
            return
        self.seq = self.seq % (2**32 - 1) + 1
        self.active_seq = self.seq
        self.state, self.status = "WAIT_ACK", f"Sent {label} | waiting for ACK"
        self.deadline = now + ACK_TIMEOUT
        self._clear()
        try:
            self.send({"seq": self.seq, "class": label, "confidence": float(confidence)})
        except Exception as exc:
            self.fault(f"USB send failed: {exc}")


class ESP32Link:
    def __init__(self, port, baud=115200):
        import serial
        self.serial = serial.Serial(port, baudrate=baud, timeout=0, write_timeout=1.0)
        self.buffer = bytearray()
        self.discard_line = False
        # Opening USB serial may reset the DevKit. Give it time to boot.
        time.sleep(2.5)
        print(f"USB connected: {port} @ {baud}", flush=True)

    def send(self, command):
        data = (json.dumps(command, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")
        count = self.serial.write(data)
        if count != len(data):
            raise IOError("Incomplete USB serial write")
        print("TX:", data.decode("ascii").strip(), flush=True)

    def poll(self):
        messages = []
        data = self.serial.read(min(self.serial.in_waiting, 8192))
        for byte in data:
            if byte == 10:
                if not self.discard_line:
                    line = self.buffer.decode("utf-8", errors="replace").strip()
                    if line:
                        print("RX:", line, flush=True)
                        try:
                            obj = json.loads(line)
                            if isinstance(obj, dict):
                                messages.append(obj)
                        except ValueError:
                            pass  # Firmware boot/debug messages are not ACKs.
                self.buffer.clear()
                self.discard_line = False
            elif not self.discard_line:
                if len(self.buffer) < 2048:
                    self.buffer.append(byte)
                else:
                    self.buffer.clear()
                    self.discard_line = True
        return messages

    def close(self):
        self.serial.close()
