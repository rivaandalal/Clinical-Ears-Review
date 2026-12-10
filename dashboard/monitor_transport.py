"""Bounded CEU2 USB transport. No inference, Firebase, or recording side effects."""
from __future__ import annotations
import asyncio
from collections import deque
from dataclasses import dataclass
import json
import struct
import time
import zlib

HEADER = struct.Struct('<4sBBHIIQII')
MAGIC = b'CEU2'
FORMAT = dict(firmware_id='clinical-ears-usb-v1', sample_rate=16000, channels=1,
              sample_width=2, encoding='s16le', frame_samples=320, bclk_gpio=6,
              ws_gpio=4, sd_gpio=5, mic_channel='left', hpf_hz=100, gain_db=-10, i2s_shift=11)


@dataclass
class Frame:
    kind: int
    stream: int
    sequence: int
    first_sample: int
    queue_drops: int
    dma_overruns: int
    payload: bytes
    corruptions: int


@dataclass
class AudioPacket:
    pcm: bytes
    details: dict
    gap_reason: str | None = None


class Decoder:
    """Resynchronize after corrupt data; the next packet exposes discontinuity."""
    def __init__(self):
        self.buffer = bytearray()
        self.corruptions = 0

    def feed(self, chunk):
        if len(chunk) > 4096:
            raise ValueError('USB reads must be bounded to 4096 bytes')
        self.buffer.extend(chunk)
        frames = []
        while len(self.buffer) >= HEADER.size:
            if self.buffer[:4] != MAGIC:
                index = self.buffer.find(MAGIC, 1)
                del self.buffer[:index if index >= 0 else len(self.buffer)-3]
                self.corruptions += 1
                continue
            _, version, kind, length, stream, seq, sample, drops, overruns = HEADER.unpack_from(self.buffer)
            if version != 1 or kind not in (1, 2, 3) or not 0 < length <= 640 or (kind == 2 and length != 640):
                del self.buffer[0]
                self.corruptions += 1
                continue
            size = HEADER.size+length+4
            if len(self.buffer) < size:
                break
            body = bytes(self.buffer[:size-4])
            if zlib.crc32(body) != struct.unpack_from('<I', self.buffer, size-4)[0]:
                del self.buffer[0]
                self.corruptions += 1
                continue
            frames.append(Frame(kind, stream, seq, sample, drops, overruns, body[HEADER.size:], self.corruptions))
            del self.buffer[:size]
        return frames


class Continuity:
    def __init__(self):
        self.previous = None

    def accept(self, frame):
        prior = self.previous
        reason = None
        if prior is None and (frame.sequence or frame.first_sample or frame.queue_drops or frame.dma_overruns):
            reason = 'usb_initial_audio_gap'
        if prior:
            if frame.stream != prior.stream:
                reason = 'usb_stream_restarted'
            elif frame.corruptions != prior.corruptions:
                reason = 'usb_crc_or_framing_loss'
            elif frame.dma_overruns != prior.dma_overruns:
                reason = 'usb_i2s_overrun_unknown_sample_loss'
            elif frame.sequence != (prior.sequence+1) % 2**32 or frame.first_sample != prior.first_sample+320:
                reason = 'usb_sequence_or_sample_gap'
            elif frame.queue_drops != prior.queue_drops:
                reason = 'usb_firmware_queue_loss'
        self.previous = frame
        return AudioPacket(frame.payload, dict(transport='usb_serial', firmware_id=FORMAT['firmware_id'],
            usb_stream_id=str(frame.stream), device_sequence_start=frame.sequence, device_sequence_end=frame.sequence,
            device_sample_start=frame.first_sample, device_sample_end=frame.first_sample+320,
            firmware_queue_drops=frame.queue_drops, firmware_dma_overruns=frame.dma_overruns,
            transport_corruptions=frame.corruptions, transport_continuity_verified=reason is None), reason)


def validate_info(frame):
    if frame.kind == 3:
        raise ValueError('USB microphone I2S initialization failed')
    try:
        info = json.loads(frame.payload)
    except (ValueError, UnicodeError):
        raise ValueError('Invalid USB format metadata') from None
    if not isinstance(info, dict) or any(info.get(k) != v for k, v in FORMAT.items()) or info.get('streaming') is not True:
        raise ValueError('USB firmware audio format does not match the approved profile')
    return info


def locate_port(config):
    from serial.tools import list_ports
    matches = [p for p in list_ports.comports() if p.vid == 0x303a and p.pid == 0x1001
               and p.serial_number == config['usb_serial_number']]
    if len(matches) != 1:
        raise OSError('The identified Clinical Ears USB device is absent or ambiguous')
    return matches[0].device


class USBStream:
    def __init__(self, config):
        self.config = config
        self.serial = None
        self.decoder = Decoder()
        self.frames = deque()
        self.continuity = Continuity()
        self.metadata = None

    async def __aenter__(self):
        import serial
        self.serial = serial.Serial(port=None, baudrate=115200, timeout=.1, write_timeout=.5, exclusive=True)
        # Hardware CDC, not UART bitrate. Never use the esptool reset-line sequence here.
        self.serial.dtr = True
        self.serial.rts = False
        self.serial.port = locate_port(self.config)
        try:
            self.serial.open()
            self.serial.reset_input_buffer()
            self.serial.write(b'CE_START\n')
            deadline = time.monotonic()+4
            while time.monotonic() < deadline:
                frame = await asyncio.wait_for(self._frame(), max(.01, deadline-time.monotonic()))
                if frame.kind in (1, 3):
                    self.metadata = validate_info(frame)
                    return self
            raise TimeoutError('USB firmware did not confirm its audio format')
        except BaseException:
            await self.__aexit__(None, None, None)
            raise

    async def _frame(self):
        # Small synchronous serial reads run only in the dedicated acquisition thread.
        while not self.frames:
            self.frames.extend(self.decoder.feed(self.serial.read(min(4096, max(1, self.serial.in_waiting)))))
            await asyncio.sleep(0)
        return self.frames.popleft()

    async def recv(self):
        while True:
            frame = await self._frame()
            if frame.kind in (1, 3):
                self.metadata = validate_info(frame)
                continue
            return self.continuity.accept(frame)

    async def __aexit__(self, *args):
        if self.serial is not None:
            try:
                if self.serial.is_open:
                    self.serial.write(b'CE_STOP\n')
            except Exception:
                pass
            finally:
                self.serial.close()
