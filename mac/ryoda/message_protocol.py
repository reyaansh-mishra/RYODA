"""Python mirror of the ESP message protocol.

Source of truth: ``ESP/V1/main/includes/MessageProtocol.h`` and
``ESP/V1/main/src/MsgProto/MessageProtocol.cpp`` (``encode`` / ``decode``).

C definitions::

    enum TYPE : uint8_t { TYPE_REPLY=0x1, TYPE_MOVE=0x2, TYPE_TURN=0x3,
                          DONOT_SEND=0x4, SEND=0x5 };
    enum STATUS : uint8_t { STATUS_SUCCESS=0x1, STATUS_ACCEPTED=0x2,
                            STATUS_FAIL=0x3, STATUS_NOT_ACCEPTED=0x4 };
    typedef uint32_t id_t;
    typedef int32_t  millimeters_t;
    typedef int32_t  degrees_t;
    struct MESSAGE {
        enum TYPE type;                       /* header */
        id_t      id;
        union { millimeters_t distance;       /* body/payload (4 bytes) */
                degrees_t     degrees;
                enum STATUS   status; };
    };

Wire format produced by C ``encode`` and consumed by C ``decode`` (and by the
ESP ``mic_test.c`` control path after the matching fix there): a **9-byte
little-endian** frame, no CRC::

    byte 0      : enum TYPE          (uint8_t)
    bytes 1..4  : id_t id            (uint32 LE)
    bytes 5..8  : payload            (uint32 LE)

Payload rule (copied verbatim from C ``encode``):
  * ``TYPE_MOVE``  -> ``distance`` (int32 LE)
  * ``TYPE_TURN``  -> ``degrees``  (int32 LE)
  * ``TYPE_REPLY`` -> ``status``   (enum STATUS, written as u32 LE; ``decode``
                                     reads u32 then casts to uint8 STATUS)
  * ``DONOT_SEND`` / ``SEND`` -> 0
  * (unknown type -> 0 in C; we mirror that)

NOTE on naming: the C enum member is ``DONOT_SEND`` (not ``DO_NOT_SEND``).
``DO_NOT_SEND`` is provided here only as a Python alias.

This task only needs ``DONOT_SEND`` / ``SEND``: send a zeroed ``MESSAGE`` with
only ``type`` set (``id=0``, payload=0); the ESP firmware ignores everything
but ``type`` for those two types.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

# ---- enum TYPE : uint8_t ----
TYPE_REPLY = 0x1
TYPE_MOVE = 0x2
TYPE_TURN = 0x3
DONOT_SEND = 0x4          # C member name is DONOT_SEND (not DO_NOT_SEND)
SEND = 0x5

# User-facing alias for the requested spelling; C member stays DONOT_SEND.
DO_NOT_SEND = DONOT_SEND

# ---- enum STATUS : uint8_t ----
STATUS_SUCCESS = 0x1
STATUS_ACCEPTED = 0x2
STATUS_FAIL = 0x3
STATUS_NOT_ACCEPTED = 0x4

UINT8_MAX = 0xFF
UINT32_MAX = 0xFFFFFFFF
INT32_MIN = -0x80000000
INT32_MAX = 0x7FFFFFFF

# 9-byte wire frame; little-endian. struct.calcsize("<BII") == 9.
WIRE = struct.Struct("<BII")
MESSAGE_ENCODED_SIZE = WIRE.size          # == 9; matches C MESSAGE_ENCODED_SIZE
# sizeof(struct MESSAGE) on ESP32-S3 (no packing; 4-byte align); informational.
MESSAGE_STRUCT_SIZE = 12

PAYLOAD_TYPES = (TYPE_MOVE, TYPE_TURN, TYPE_REPLY, DONOT_SEND, SEND)


@dataclass
class MESSAGE:
    """struct MESSAGE. `payload` stands for the union member
    (distance / degrees / status); it is ignored for DONOT_SEND / SEND."""

    type: int
    id: int = 0
    payload: int = 0

    # union-member aliases (read/write the same `payload` slot)
    @property
    def distance(self) -> int:
        return self.payload

    @distance.setter
    def distance(self, value: int) -> None:
        self.payload = value

    @property
    def degrees(self) -> int:
        return self.payload

    @degrees.setter
    def degrees(self, value: int) -> None:
        self.payload = value

    @property
    def status(self) -> int:
        return self.payload

    @status.setter
    def status(self, value: int) -> None:
        self.payload = value


def _u8(value: int) -> int:
    return int(value) & UINT8_MAX


def _u32(value: int) -> int:
    return int(value) & UINT32_MAX


def _i32(value: int) -> int:
    """Clamp/truncate to int32 then return the two's-complement bit pattern."""
    v = int(value)
    if v < INT32_MIN or v > INT32_MAX:
        v = ((v - INT32_MIN) % (1 << 32)) + INT32_MIN
    return v & UINT32_MAX


def encode(msg: MESSAGE) -> bytes:
    """Mirror of C `encode`: 9-byte little-endian wire frame.

    Payload = distance (TYPE_MOVE) / degrees (TYPE_TURN) / status (TYPE_REPLY)
    / 0 (DONOT_SEND, SEND, or anything else), exactly like the C switch.
    """
    payload = 0
    if msg.type == TYPE_MOVE:
        payload = _i32(msg.payload)
    elif msg.type == TYPE_TURN:
        payload = _i32(msg.payload)
    elif msg.type == TYPE_REPLY:
        payload = _u32(msg.payload)
    elif msg.type in (DONOT_SEND, SEND):
        payload = 0
    # unknown type -> payload 0 (C leaves `payload` at its 0 initializer)
    return WIRE.pack(_u8(msg.type), _u32(msg.id), payload)


def decode(src: bytes) -> MESSAGE:
    """Mirror of C `decode`: parse a 9-byte little-endian wire frame.

    Reads at least MESSAGE_ENCODED_SIZE bytes from `src`. TYPE_REPLY payload is
    masked to uint8 STATUS like `static_cast<enum STATUS>(...)`; MOVE/TURN
    payload is returned as signed int32; DONOT_SEND/SEND payload is ignored.
    """
    if len(src) < MESSAGE_ENCODED_SIZE:
        raise ValueError(f"need {MESSAGE_ENCODED_SIZE} bytes, got {len(src)}")
    msg_type, msg_id, payload = WIRE.unpack_from(src, 0)
    msg = MESSAGE(type=msg_type, id=msg_id, payload=0)
    if msg_type == TYPE_REPLY:
        msg.payload = payload & UINT8_MAX              # cast to uint8 enum STATUS
    elif msg_type in (TYPE_MOVE, TYPE_TURN):
        msg.payload = payload - (1 << 32) if payload >= (1 << 31) else payload
    # DONOT_SEND / SEND: payload left 0
    return msg


def message(msg_type: int, msg_id: int = 0, payload: int = 0) -> MESSAGE:
    """Convenience constructor."""
    return MESSAGE(type=_u8(msg_type), id=msg_id, payload=payload)


def donot_send(msg_id: int = 0) -> MESSAGE:
    """MESSAGE with only TYPE set to DONOT_SEND (id/payload 0)."""
    return MESSAGE(type=DONOT_SEND, id=msg_id, payload=0)


def send(msg_id: int = 0) -> MESSAGE:
    """MESSAGE with only TYPE set to SEND (id/payload 0)."""
    return MESSAGE(type=SEND, id=msg_id, payload=0)


def donot_send_frame(msg_id: int = 0) -> bytes:
    """9-byte wire frame for DONOT_SEND."""
    return encode(donot_send(msg_id))


def send_frame(msg_id: int = 0) -> bytes:
    """9-byte wire frame for SEND."""
    return encode(send(msg_id))
