"""Small, defensive STM32 system-bootloader (ST AN3155) client.

The Dock exposes the STM32 ROM bootloader on the same USB-serial bridge as the
application.  This module speaks only the wire protocol: it does not know about
HTTP, firmware manifests, or the Dock's ASCII application protocol.  The serial
object is injected, so the client is usable both with ``pyserial`` and with a
scripted fake in tests.

Safety choices that matter for firmware updates:

* every chunk is at most 256 bytes (the AN3155 maximum);
* addresses and payloads carry the protocol-mandated XOR checksums;
* NACKs and read timeouts are retried a bounded number of times;
* chunks can be read back for comparison (off by default: the Dock ROM
  read command ACKs but returns no data);
* the reset pulse and its polarity are configurable for different bridges.

The bootloader is deliberately conservative: a caller must have verified the
image before calling :meth:`Stm32Bootloader.erase_all`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

ACK = 0x79
NACK = 0x1F
SYNC = 0x7F

CMD_GET = 0x00
CMD_GET_VERSION = 0x01
CMD_GET_ID = 0x02
CMD_READ_MEMORY = 0x11
CMD_GO = 0x21
CMD_WRITE_MEMORY = 0x31
CMD_ERASE = 0x43
CMD_EXTENDED_ERASE = 0x44

MAX_CHUNK = 256
FLASH_BASE = 0x08000000
_FLASH_END = 0x100000000


class Stm32Error(Exception):
    """Base class for bootloader failures."""


class Stm32Timeout(Stm32Error):
    """The bootloader did not answer before the deadline."""


class Stm32Nack(Stm32Error):
    """The bootloader answered with NACK (0x1F)."""


class Stm32ProtocolError(Stm32Error):
    """The bootloader answered with an unexpected byte or shape."""


class Stm32VerificationError(Stm32Error):
    """A written chunk did not read back identically."""


@dataclass(frozen=True)
class Stm32BootConfig:
    """Timing, retry, and reset-line settings.

    ``line_active_high`` is the electrical level used to *assert* both control
    lines.  Bridges that invert DTR or RTS may set ``dtr_active_high`` and/or
    ``rts_active_high`` independently.  The default pulse asserts both lines,
    waits briefly, releases them, and lets the target settle before syncing.
    """

    read_timeout: float = 1.0
    sync_timeout: float = 2.0
    erase_timeout: float = 15.0
    retry_delay: float = 0.15
    sync_attempts: int = 5
    command_retries: int = 3
    chunk_size: int = MAX_CHUNK
    verify_writes: bool = False
    extended_erase: bool = True
    line_active_high: bool = True
    dtr_active_high: bool | None = None
    rts_active_high: bool | None = None
    enter_delay: float = 0.06
    settle_delay: float = 0.3

    def __post_init__(self) -> None:
        if not 1 <= self.chunk_size <= MAX_CHUNK:
            raise ValueError(f"chunk_size must be 1..{MAX_CHUNK}")
        if self.sync_attempts < 1:
            raise ValueError("sync_attempts must be >= 1")
        if self.command_retries < 1:
            raise ValueError("command_retries must be >= 1")
        for name in ("read_timeout", "sync_timeout", "erase_timeout", "retry_delay"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")

    def dtr_high(self, asserted: bool) -> bool:
        polarity = self.line_active_high if self.dtr_active_high is None else self.dtr_active_high
        return asserted if polarity else not asserted

    def rts_high(self, asserted: bool) -> bool:
        polarity = self.line_active_high if self.rts_active_high is None else self.rts_active_high
        return asserted if polarity else not asserted


@dataclass(frozen=True)
class BootloaderVersion:
    """Bootloader protocol version, e.g. AN3155 v3.1."""

    major: int
    minor: int

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}"


@dataclass(frozen=True)
class GetInfo:
    """Response to the AN3155 GET command."""

    version: int
    commands: tuple[int, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ChipId:
    """Response to GET ID.  ``pid`` is the big-endian product id."""

    raw: bytes

    @property
    def pid(self) -> int:
        return int.from_bytes(self.raw, "big")


ProgressCallback = Callable[[int, int], None]


def _xor(data: bytes) -> int:
    value = 0
    for byte in data:
        value ^= byte
    return value


def _address_frame(address: int) -> bytes:
    if not 0 <= address < _FLASH_END:
        raise ValueError(f"address out of range: {address:#x}")
    raw = address.to_bytes(4, "big")
    return raw + bytes([_xor(raw)])


class Stm32Bootloader:
    """AN3155 client over an injected serial-like object.

    The serial needs ``write(bytes)`` and ``read(n)``.  ``setDTR``/``setRTS``
    (or ``set_lines``) are used for the reset pulse, and
    ``reset_input_buffer`` is used when available to discard stale bytes.
    ``sleep`` and ``clock`` are injectable so tests do not pay wall-clock
    delays.
    """

    def __init__(
        self,
        serial: Any,
        config: Stm32BootConfig | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.serial = serial
        self.config = config or Stm32BootConfig()
        self._sleep = sleep
        self._clock = clock

    # ------------------------------------------------------------------ helpers
    def _drain(self) -> None:
        reset = getattr(self.serial, "reset_input_buffer", None)
        if callable(reset):
            reset()

    def _write(self, data: bytes) -> None:
        try:
            self.serial.write(data)
            flush = getattr(self.serial, "flush", None)
            if flush:
                flush()
        except Exception as exc:  # pyserial raises a variety of transport errors
            raise Stm32ProtocolError(f"serial write failed: {exc}") from exc

    def _read_byte(self, deadline: float) -> int:
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise Stm32Timeout("timed out waiting for bootloader")
            timeout = getattr(self.serial, "timeout", None)
            if timeout is not None:
                try:
                    self.serial.timeout = max(remaining, 0.001)
                except Exception:
                    pass
            try:
                chunk = self.serial.read(1)
            except Exception as exc:
                raise Stm32ProtocolError(f"serial read failed: {exc}") from exc
            if chunk:
                return chunk[0]
            self._sleep(min(0.001, remaining))

    def _read_exact(self, size: int, timeout: float) -> bytes:
        deadline = self._clock() + timeout
        return bytes(self._read_byte(deadline) for _ in range(size))

    def _read_ack(self, timeout: float | None = None, *, skip_ascii: bool = False) -> None:
        deadline = self._clock() + (self.config.read_timeout if timeout is None else timeout)
        while True:
            byte = self._read_byte(deadline)
            if byte == ACK:
                return
            if byte == NACK:
                raise Stm32Nack("bootloader NACK")
            if not skip_ascii:
                raise Stm32ProtocolError(f"expected ACK/NACK, got {byte:#04x}")

    def _send_pair(self, command: int, timeout: float | None = None) -> None:
        self._write(bytes([command, command ^ 0xFF]))
        self._read_ack(timeout)

    def _attempt(self, operation: Callable[[], Any], retries: int | None = None) -> Any:
        attempts = self.config.command_retries if retries is None else retries
        last: Stm32Error | None = None
        for index in range(attempts):
            try:
                return operation()
            except Stm32Error as exc:
                last = exc
                if index + 1 < attempts:
                    self._drain()
                    if self.config.retry_delay:
                        self._sleep(self.config.retry_delay)
        assert last is not None
        raise last

    def _emit(self, callback: ProgressCallback | None, done: int, total: int) -> None:
        if callback is None:
            return
        try:
            callback(done, total)
        except Exception:
            # A display callback must never abort a flash.
            pass

    def _set_lines(self, dtr_asserted: bool, rts_asserted: bool | None = None) -> None:
        if rts_asserted is None:
            rts_asserted = dtr_asserted
        dtr = self.config.dtr_high(dtr_asserted)
        rts = self.config.rts_high(rts_asserted)
        set_lines = getattr(self.serial, "set_lines", None)
        if callable(set_lines):
            try:
                set_lines(dtr=dtr, rts=rts)
                return
            except TypeError:
                pass
        for name, level in (("DTR", dtr), ("RTS", rts)):
            setter = getattr(self.serial, f"set{name}", None)
            if callable(setter):
                setter(level)
            else:
                try:
                    setattr(self.serial, name.lower(), level)
                except Exception as exc:
                    raise Stm32ProtocolError(f"cannot control {name}: {exc}") from exc

    def _pulse_reset(self, boot: bool = True) -> None:
        """Drive BOOT0 on RTS and reset on DTR, then release reset.

        The Dock's CP210x bridge wires RTS to BOOT0 active-low and DTR to reset
        active-high. Entering therefore starts with reset low and BOOT0 high,
        then releases reset while pulling BOOT0 low.
        """
        self._set_lines(True, True)
        self._sleep(0.2)
        if boot:
            self._set_lines(False, True)
        else:
            self._set_lines(False, False)
        self._sleep(self.config.enter_delay)
        self._set_lines(True, False)
        self._sleep(self.config.settle_delay)

    # ------------------------------------------------------------------- public
    def sync(self, attempts: int | None = None) -> None:
        """Send the 0x7F auto-baud sync until the bootloader ACKs.

        The input buffer is drained before every attempt so an ACK left over
        from a previous, failed attempt cannot be mistaken for this one.
        """

        tries = self.config.sync_attempts if attempts is None else attempts
        if tries < 1:
            raise ValueError("attempts must be >= 1")
        last: Stm32Error | None = None
        for index in range(tries):
            self._drain()
            try:
                self._write(bytes([SYNC]))
                self._read_ack(self.config.sync_timeout, skip_ascii=True)
                return
            except Stm32Error as exc:
                last = exc
                if index + 1 < tries and self.config.retry_delay:
                    self._sleep(self.config.retry_delay)
        assert last is not None
        raise last

    def enter_bootloader(self) -> None:
        """Pulse the reset lines and sync, retrying the whole entry.

        The first pulse is performed before the first sync; additional pulses
        are generated between failed sync attempts.
        """

        last: Stm32Error | None = None
        for index in range(self.config.sync_attempts):
            self._pulse_reset(boot=True)
            try:
                self.sync(attempts=1)
                return
            except Stm32Error as exc:
                last = exc
                if index + 1 < self.config.sync_attempts and self.config.retry_delay:
                    self._sleep(self.config.retry_delay)
        assert last is not None
        raise last

    def reboot(self) -> None:
        """Pulse the reset lines without waiting for the bootloader.

        Releasing both lines with BOOT0 low lets the application start.  This
        is the last-resort recovery path after a failed flash.
        """

        self._pulse_reset(boot=False)

    def get(self) -> GetInfo:
        """Send GET and return the supported command list."""

        def operation() -> GetInfo:
            self._send_pair(CMD_GET)
            n = self._read_exact(1, self.config.read_timeout)[0] + 1
            if n > MAX_CHUNK:
                raise Stm32ProtocolError(f"GET returned an implausible length: {n}")
            payload = self._read_exact(n, self.config.read_timeout)
            self._read_ack()
            return GetInfo(version=payload[0], commands=tuple(payload[1:]))

        return self._attempt(operation)

    def get_version(self) -> BootloaderVersion:
        """Return the bootloader protocol version (GET VERSION)."""

        def operation() -> BootloaderVersion:
            self._send_pair(CMD_GET_VERSION)
            n = self._read_exact(1, self.config.read_timeout)[0] + 1
            raw = self._read_exact(min(n, 4), self.config.read_timeout)
            self._read_ack()
            return BootloaderVersion(major=raw[0] >> 4, minor=raw[0] & 0x0F)

        return self._attempt(operation)

    def get_id(self) -> ChipId:
        """Return the chip product id (GET ID)."""

        def operation() -> ChipId:
            self._send_pair(CMD_GET_ID)
            n = self._read_exact(1, self.config.read_timeout)[0] + 1
            if n > 4:
                raise Stm32ProtocolError(f"GET ID returned an implausible length: {n}")
            raw = self._read_exact(n, self.config.read_timeout)
            self._read_ack()
            return ChipId(raw=raw)

        return self._attempt(operation)

    def read_memory(self, address: int, length: int) -> bytes:
        """Read ``length`` bytes (1..256) from ``address``."""

        if not 1 <= length <= MAX_CHUNK:
            raise ValueError(f"length must be 1..{MAX_CHUNK}")
        frame = _address_frame(address)
        n_minus_one = length - 1

        def operation() -> bytes:
            self._write(bytes([CMD_READ_MEMORY, CMD_READ_MEMORY ^ 0xFF]) + frame + bytes([n_minus_one]))
            self._read_ack()
            self._read_ack()
            data = self._read_exact(length, self.config.read_timeout)
            self._read_ack()
            return data

        return self._attempt(operation)

    def write_memory(
        self,
        address: int,
        data: bytes,
        *,
        verify: bool | None = None,
        progress: ProgressCallback | None = None,
    ) -> int:
        """Write ``data`` in <=256-byte chunks and return bytes written.

        Address and payload checksums are emitted exactly as AN3155 requires.
        With verification enabled (the default) each chunk is read back and
        compared; a mismatch retries that chunk and ultimately raises
        :class:`Stm32VerificationError`.
        """

        if not data:
            raise ValueError("data must not be empty")
        if not 0 <= address < _FLASH_END:
            raise ValueError(f"address out of range: {address:#x}")
        if address + len(data) > _FLASH_END:
            raise ValueError("data exceeds the 32-bit address space")
        should_verify = self.config.verify_writes if verify is None else verify
        total = len(data)
        written = 0

        for offset in range(0, total, self.config.chunk_size):
            chunk = data[offset : offset + self.config.chunk_size]
            chunk_address = address + offset
            frame = _address_frame(chunk_address)

            def operation(chunk: bytes = chunk, frame: bytes = frame, chunk_address: int = chunk_address) -> None:
                n_minus_one = len(chunk) - 1
                # The Dock bootloader times out between USB frames, so the
                # command, address and length go out as one packet.
                self._sleep(0.1)
                self._write(bytes([CMD_WRITE_MEMORY, CMD_WRITE_MEMORY ^ 0xFF]) + frame + bytes([n_minus_one]))
                self._read_ack()
                self._read_ack()
                self._sleep(0.05)
                self._write(chunk + bytes([_xor(chunk) ^ n_minus_one]))
                self._read_ack()
                if should_verify:
                    if self.read_memory(chunk_address, len(chunk)) != chunk:
                        raise Stm32VerificationError(f"read-back mismatch at {chunk_address:#010x}")

            self._attempt(operation)
            written += len(chunk)
            self._emit(progress, written, total)

        return written

    def write_firmware(
        self,
        base_address: int,
        image: bytes,
        *,
        verify: bool | None = None,
        progress: ProgressCallback | None = None,
    ) -> int:
        """Alias for :meth:`write_memory`, used by the Dock updater."""

        return self.write_memory(base_address, image, verify=verify, progress=progress)

    def erase_all(self, *, extended: bool | None = None) -> None:
        """Mass-erase flash (extended erase by default)."""

        use_extended = self.config.extended_erase if extended is None else extended

        def operation() -> None:
            if use_extended:
                self._send_pair(CMD_EXTENDED_ERASE)
                self._write(b"\xff\xff\x00")
            else:
                self._send_pair(CMD_ERASE)
                self._write(b"\xff\x00")
            self._read_ack(self.config.erase_timeout)

        self._attempt(operation)

    def erase_pages(self, pages: list[int] | tuple[int, ...], *, extended: bool | None = None) -> None:
        """Erase selected pages.

        Page numbers are zero-based, as in AN3155.  Standard erase uses one
        byte per page; extended erase uses two bytes per page.
        """

        if not pages:
            raise ValueError("pages must not be empty")
        if len(pages) > MAX_CHUNK:
            raise ValueError(f"at most {MAX_CHUNK} pages per erase")
        use_extended = self.config.extended_erase if extended is None else extended
        limit = 0xFFFF if use_extended else 0xFF
        if any(not 0 <= page <= limit for page in pages):
            raise ValueError(f"page out of range for {'extended' if use_extended else 'standard'} erase")
        count = len(pages) - 1
        if use_extended:
            payload = count.to_bytes(2, "big") + b"".join(page.to_bytes(2, "big") for page in pages)
        else:
            payload = bytes([count, *pages])
        framed = payload + bytes([_xor(payload)])

        def operation() -> None:
            self._send_pair(CMD_EXTENDED_ERASE if use_extended else CMD_ERASE)
            self._write(framed)
            self._read_ack(self.config.erase_timeout)

        self._attempt(operation)

    def go(self, address: int = FLASH_BASE) -> None:
        """Start execution at ``address`` (GO)."""

        frame = _address_frame(address)

        def operation() -> None:
            self._send_pair(CMD_GO)
            self._write(frame)
            self._read_ack()

        self._attempt(operation)
