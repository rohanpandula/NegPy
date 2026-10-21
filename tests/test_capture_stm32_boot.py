"""Protocol tests for the AN3155 bootloader client, using a scripted fake."""

from __future__ import annotations

import pytest

from negpy.infrastructure.capture.stm32_boot import (
    ACK,
    CMD_EXTENDED_ERASE,
    CMD_GET,
    CMD_GET_ID,
    CMD_GET_VERSION,
    CMD_GO,
    CMD_READ_MEMORY,
    CMD_WRITE_MEMORY,
    NACK,
    SYNC,
    BootloaderVersion,
    ChipId,
    Stm32BootConfig,
    Stm32Bootloader,
    Stm32Nack,
    Stm32Timeout,
    Stm32VerificationError,
)


def _xor(data: bytes) -> int:
    value = 0
    for byte in data:
        value ^= byte
    return value


class FakeBootloaderSerial:
    """Tiny AN3155 target: ACKs valid frames and stores flash writes."""

    def __init__(self) -> None:
        self.out = bytearray()
        self.command = None
        self.state = "idle"
        self.frame = bytearray()
        self.payload = bytearray()
        self.expected = 0
        self.address = 0
        self.memory = bytearray(b"\xff" * 4096)
        self.writes: list[tuple[int, bytes]] = []
        self.go_addresses: list[int] = []
        self.erase_frames: list[tuple[int, bytes]] = []
        self.commands: list[int] = []
        self.sync_count = 0
        self.sync_nacks = 0
        self.silent = False
        self.nack_commands: dict[int, int] = {}
        self.corrupt_reads = 0
        self.line_events: list[tuple[bool, bool]] = []
        self.dtr = False
        self.rts = False
        self.timeout = 0.01

    # serial API -------------------------------------------------------------
    def write(self, data: bytes) -> None:
        for byte in data:
            self._consume(byte)

    def read(self, size: int = 1) -> bytes:
        if not self.out:
            return b""
        chunk = bytes(self.out[:size])
        del self.out[:size]
        return chunk

    def reset_input_buffer(self) -> None:
        self.out.clear()

    @staticmethod
    def _offset(address: int) -> int:
        base = 0x08000000
        return address - base if address >= base else address

    def setDTR(self, value: bool) -> None:
        self.dtr = value

    def setRTS(self, value: bool) -> None:
        self.rts = value

    def set_lines(self, *, dtr: bool, rts: bool) -> None:
        self.dtr, self.rts = dtr, rts
        self.line_events.append((dtr, rts))

    @property
    def get_commands(self) -> tuple[int, ...]:
        return (CMD_GET, CMD_GET_VERSION, CMD_GET_ID, CMD_READ_MEMORY, CMD_GO, CMD_WRITE_MEMORY, CMD_EXTENDED_ERASE)

    # protocol ---------------------------------------------------------------
    def _ack(self) -> None:
        if not self.silent:
            self.out.append(ACK)

    def _nack(self) -> None:
        if not self.silent:
            self.out.append(NACK)

    def _consume(self, byte: int) -> None:
        if self.state == "idle":
            if byte == SYNC:
                self.sync_count += 1
                if self.sync_nacks:
                    self.sync_nacks -= 1
                    self._nack()
                else:
                    self._ack()
                return
            self.command = byte
            self.state = "complement"
            return

        if self.state == "complement":
            self.state = "idle"
            if byte != (self.command ^ 0xFF):
                self._nack()
                return
            assert self.command is not None
            self.commands.append(self.command)
            remaining = self.nack_commands.get(self.command, 0)
            if remaining:
                self.nack_commands[self.command] = remaining - 1
                self._nack()
                return
            if self.command == CMD_GET:
                self._ack()
                self.out.extend(bytes([len(self.get_commands), 0x31, *self.get_commands]))
                self._ack()
            elif self.command == CMD_GET_VERSION:
                self._ack()
                self.out.extend(b"\x01\x10\x00")
                self._ack()
            elif self.command == CMD_GET_ID:
                self._ack()
                self.out.extend(b"\x01\x04\x31")
                self._ack()
            elif self.command in (CMD_WRITE_MEMORY, CMD_READ_MEMORY, CMD_GO):
                self._ack()
                self.state = "address"
                self.frame.clear()
            elif self.command in (CMD_EXTENDED_ERASE, 0x43):
                self._ack()
                self.state = "erase"
                self.frame.clear()
            else:
                self._nack()
            return

        if self.state == "address":
            self.frame.append(byte)
            assert self.command is not None
            # GO is address-only; write/read carry the length in that packet.
            need = 5 if self.command == CMD_GO else 6
            if len(self.frame) < need:
                return
            frame, self.frame = bytes(self.frame), bytearray()
            if _xor(frame[:5]) != 0:
                self.state = "idle"
                self._nack()
                return
            self.address = int.from_bytes(frame[:4], "big")
            if self.command == CMD_GO:
                self._ack()
                self.go_addresses.append(self.address)
                self.state = "idle"
                return
            self.expected = frame[5] + 1
            self._ack()
            if self.command == CMD_READ_MEMORY:
                offset = self._offset(self.address)
                data = bytes(self.memory[offset : offset + self.expected])
                if self.corrupt_reads:
                    self.corrupt_reads -= 1
                    data = bytes([data[0] ^ 0xFF, *data[1:]])
                self.out.extend(data)
                self._ack()
                self.state = "idle"
            else:
                self.payload.clear()
                self.state = "data"
            return

        if self.state == "data":
            self.payload.append(byte)
            if len(self.payload) < self.expected + 1:
                return
            frame, self.payload = bytes(self.payload), bytearray()
            self.state = "idle"
            if _xor(bytes([self.expected - 1]) + frame) != 0:
                self._nack()
                return
            data = frame[:-1]
            offset = self._offset(self.address)
            self.memory[offset : offset + len(data)] = data
            self.writes.append((self.address, data))
            self._ack()
            return

        if self.state == "erase":
            self.frame.append(byte)
            frame = bytes(self.frame)
            complete = False
            if self.command == CMD_EXTENDED_ERASE:
                if len(frame) >= 3 and frame[:2] == b"\xff\xff":
                    complete = True
                elif len(frame) >= 2:
                    count = int.from_bytes(frame[:2], "big") + 1
                    complete = len(frame) >= 2 + 2 * count + 1
            else:
                if frame[:1] == b"\xff":
                    complete = len(frame) >= 2
                elif len(frame) >= 1:
                    complete = len(frame) >= 1 + (frame[0] + 1) + 1
            if complete:
                self.erase_frames.append((self.command, frame))
                assert self.command is not None
                self.state = "idle"
                self.frame.clear()
                valid = _xor(frame) == (0xFF if frame == b"\xff\x00" else 0)
                if not valid:
                    self._nack()
                else:
                    self._ack()


def make_boot(**overrides):
    config = Stm32BootConfig(
        read_timeout=0.02,
        sync_timeout=0.02,
        erase_timeout=0.05,
        retry_delay=0,
        settle_delay=0,
        **overrides,
    )
    serial = FakeBootloaderSerial()
    boot = Stm32Bootloader(serial, config, sleep=lambda _seconds: None)
    return boot, serial


def test_enter_pulses_lines_and_syncs() -> None:
    boot, serial = make_boot()
    boot.enter_bootloader()
    assert serial.line_events == [(True, True), (False, True), (True, False)]
    assert serial.sync_count == 1


def test_line_polarity_is_configurable() -> None:
    boot, serial = make_boot(line_active_high=False)
    boot.enter_bootloader()
    assert serial.line_events == [(False, False), (True, False), (False, True)]


def test_sync_retries_nack() -> None:
    boot, serial = make_boot()
    serial.sync_nacks = 2
    boot.sync(attempts=3)
    assert serial.sync_count == 3


def test_sync_exhaustion_raises_nack() -> None:
    boot, serial = make_boot()
    serial.sync_nacks = 5
    with pytest.raises(Stm32Nack):
        boot.sync(attempts=2)
    assert serial.sync_count == 2


def test_enter_repulses_after_failed_sync() -> None:
    boot, serial = make_boot(sync_attempts=3)
    serial.sync_nacks = 2
    boot.enter_bootloader()
    assert serial.sync_count == 3
    assert len(serial.line_events) == 9


def test_sync_timeout() -> None:
    boot, serial = make_boot()
    serial.silent = True
    with pytest.raises(Stm32Timeout):
        boot.sync(attempts=1)


def test_get_returns_version_and_commands() -> None:
    boot, _serial = make_boot()
    info = boot.get()
    assert info.version == 0x31
    assert info.commands == FakeBootloaderSerial().get_commands


def test_get_version_parses_nibbles() -> None:
    boot, _serial = make_boot()
    assert boot.get_version() == BootloaderVersion(1, 0)


def test_get_id_parses_big_endian_pid() -> None:
    boot, _serial = make_boot()
    assert boot.get_id() == ChipId(raw=b"\x04\x31")


def test_read_memory() -> None:
    boot, serial = make_boot()
    serial.memory[0x100:0x104] = b"TEST"
    assert boot.read_memory(0x100, 4) == b"TEST"


def test_write_chunks_and_checksums_256_256_1() -> None:
    boot, serial = make_boot()
    data = bytes(range(256)) + bytes(range(256)) + b"\xaa"
    progress: list[tuple[int, int]] = []
    assert boot.write_memory(0x08000000, data, verify=False, progress=lambda d, t: progress.append((d, t))) == 513
    assert [len(chunk) for _address, chunk in serial.writes] == [256, 256, 1]
    for address, chunk in serial.writes:
        frame = address.to_bytes(4, "big")
        assert _xor(frame + bytes([_xor(frame) ^ 0xFF])) == 0xFF
        assert _xor(bytes([len(chunk) - 1]) + chunk + bytes([_xor(chunk) ^ (len(chunk) - 1)])) == 0
    assert bytes(serial.memory[:513]) == data
    assert progress[-1] == (513, 513)


def test_write_retries_nack() -> None:
    boot, serial = make_boot()
    serial.nack_commands[CMD_WRITE_MEMORY] = 1
    assert boot.write_memory(0x08000000, b"abc", verify=False) == 3
    assert len(serial.writes) == 1


def test_write_verifies_readback() -> None:
    boot, serial = make_boot()
    boot.write_memory(0x08000000, b"verify me")
    assert bytes(serial.memory[:9]) == b"verify me"


def test_readback_mismatch_retries_chunk() -> None:
    boot, serial = make_boot()
    serial.corrupt_reads = 1
    boot.write_memory(0x08000000, b"retry", verify=True)
    assert len(serial.writes) == 2
    assert bytes(serial.memory[:5]) == b"retry"


def test_persistent_readback_mismatch_raises() -> None:
    boot, serial = make_boot(command_retries=2)
    serial.corrupt_reads = 100
    with pytest.raises(Stm32VerificationError):
        boot.write_memory(0x08000000, b"x", verify=True)
    assert len(serial.writes) == 2


def test_erase_all_extended_and_standard() -> None:
    boot, serial = make_boot()
    boot.erase_all()
    boot.erase_all(extended=False)
    assert serial.erase_frames == [
        (CMD_EXTENDED_ERASE, b"\xff\xff\x00"),
        (0x43, b"\xff\x00"),
    ]


@pytest.mark.parametrize(
    ("pages", "extended", "expected"),
    [
        ([1, 2], True, bytes.fromhex("0001 0001 0002 02")),
        ([1, 2], False, bytes.fromhex("01 01 02 02")),
    ],
)
def test_erase_pages_frames(pages, extended, expected) -> None:
    boot, serial = make_boot()
    boot.erase_pages(pages, extended=extended)
    command = CMD_EXTENDED_ERASE if extended else 0x43
    assert serial.erase_frames == [(command, expected)]


def test_go_sends_address() -> None:
    boot, serial = make_boot()
    boot.go(0x08000100)
    assert serial.go_addresses == [0x08000100]


def test_reboot_releases_lines() -> None:
    boot, serial = make_boot()
    boot.reboot()
    assert serial.line_events[0] == (True, True)
    assert serial.line_events[-1] == (True, False)


def test_invalid_chunk_size() -> None:
    with pytest.raises(ValueError):
        Stm32BootConfig(chunk_size=257)


def test_invalid_address() -> None:
    boot, _serial = make_boot()
    with pytest.raises(ValueError):
        boot.write_memory(0x1_0000_0000, b"x")


def test_empty_write_rejected() -> None:
    boot, _serial = make_boot()
    with pytest.raises(ValueError):
        boot.write_memory(0x08000000, b"")
