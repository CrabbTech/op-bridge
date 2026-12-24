"""The Field's files over USB: MTP, the mode TE's Field Kit uses (shift + COM, then T4 on the device; one MIDI message opens it from here).

macOS has no MTP of its own, so this speaks it through Apple's IOKit: nothing to install, and no other program holds the
Field's interface, which is a maker-specific one. What the Field shows (firmware 1.7.6): synth/slots/1..8 and drum/slots/1..8
with one file each under the sound's own name, synth/snapshot, synth/user, drum/user, tapes/<name>/track_1..4.wav with a
tape.json, and mixdown/side_a.wav and side_b.wav. MIDI and audio are gone while the mode is on."""
from __future__ import annotations

import ctypes as C
import functools
import struct
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass

from .jobs import check

VENDOR = 0x2367                         # Teenage Engineering
SHOWS_FILES = 0x0102                    # the product number the Field has in disk and MTP mode; it was 0x8102 while it played, with USB audio on 10 channels
SOUND = 1                               # the USB class of MIDI and audio interfaces
PIECE = 1 << 18

OK, SESSION_OPEN = 0x2001, 0x201E
OPEN, CLOSE, STORAGES, HANDLES, INFO, SEND_INFO, SEND, PARTIAL = 0x1002, 0x1003, 0x1004, 0x1007, 0x1008, 0x100C, 0x100D, 0x101B
ROOT, FOLDER = 0xFFFFFFFF, 0x3001
FORMATS = {".aif": 0x3007, ".aiff": 0x3007, ".wav": 0x3008}
REFUSALS = {0x2002: "general error", 0x2005: "operation not supported", 0x2009: "no such file", 0x200C: "storage full", 0x200D: "write-protected",
            0x200F: "access denied", 0x2015: "specification not supported", 0x201D: "invalid parameter", 0x2019: "busy"}


class FileModeError(RuntimeError):
    """The Field refused a file operation, or stopped answering."""


class Stalled(FileModeError):
    """The Field stopped sending in the middle of an operation."""


# ------------------------------------------------------------------ USB, through IOKit

class _Uuid(C.Structure):
    _fields_ = [("bytes", C.c_ubyte * 16)]


class _Request(C.Structure):            # IOUSBDevRequestTO
    _fields_ = [("kind", C.c_uint8), ("request", C.c_uint8), ("value", C.c_uint16), ("index", C.c_uint16), ("length", C.c_uint16),
                ("data", C.c_void_p), ("done", C.c_uint32), ("no_data_ms", C.c_uint32), ("complete_ms", C.c_uint32)]


_USER_CLIENT, _PLUG_IN, _INTERFACE_500 = "2d9786c69ef311d4ad51000a27052861", "c244e858109c11d491d40050e4c6426f", "6c0d38c3b0934ea7809b09fb5dddac16"
_U8, _U32, _PTR = C.c_uint8, C.c_uint32, C.c_void_p


@functools.cache
def _iokit():
    io = C.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    cf = C.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    for f, result, *args in ((io.IOServiceMatching, _PTR, C.c_char_p), (io.IOServiceGetMatchingServices, C.c_int, _U32, _PTR, C.POINTER(_U32)), (io.IOIteratorNext, _U32, _U32),
                             (io.IOObjectRelease, C.c_int, _U32), (io.IORegistryEntryCreateCFProperty, _PTR, _U32, _PTR, _PTR, _U32),
                             (io.IOCreatePlugInInterfaceForService, C.c_int, _U32, _PTR, _PTR, C.POINTER(_PTR), C.POINTER(C.c_int32)),
                             (cf.CFStringCreateWithCString, _PTR, _PTR, C.c_char_p, _U32), (cf.CFNumberGetValue, C.c_bool, _PTR, C.c_long, _PTR), (cf.CFRelease, None, _PTR),
                             (cf.CFUUIDCreateFromUUIDBytes, _PTR, _PTR, _Uuid)):
        f.restype, f.argtypes = result, list(args)
    return io, cf


def _call(thing: C.c_void_p, index: int, *args, types: tuple = ()) -> int:
    """Function number `index` of a COM-style object: a pointer to a pointer to its table of functions."""
    table = C.cast(thing, C.POINTER(C.POINTER(_PTR)))[0]
    return C.CFUNCTYPE(C.c_int, _PTR, *types)(table[index])(thing, *args)


def _interfaces() -> Iterator[tuple[int, int, int]]:
    """TE's USB interfaces as the Mac lists them, which asks no device anything: a handle that is good until the next one, the
    product number, and the class."""
    if not UsbPipe.possible:
        return
    io, cf = _iokit(); them = _U32()
    if io.IOServiceGetMatchingServices(0, io.IOServiceMatching(b"IOUSBHostInterface"), C.byref(them)):
        return

    def number(service: int, name: bytes) -> int:
        key = cf.CFStringCreateWithCString(None, name, 0x08000100); it = io.IORegistryEntryCreateCFProperty(service, key, None, 0); value = C.c_int(-1)
        cf.CFRelease(key)
        if it:
            cf.CFNumberGetValue(it, 9, C.byref(value)); cf.CFRelease(it)
        return value.value
    try:
        while service := io.IOIteratorNext(them):
            try:
                if number(service, b"idVendor") == VENDOR:
                    yield service, number(service, b"idProduct"), number(service, b"bInterfaceClass")
            finally:
                io.IOObjectRelease(service)
    finally:
        io.IOObjectRelease(them)


def mode() -> str | None:
    """"plays" or "files": what a Field on USB is there for right now. None when there is none, or this is no Mac."""
    there = {"files" if product == SHOWS_FILES else "plays" for _, product, kind in _interfaces() if product == SHOWS_FILES or kind == SOUND}
    return "files" if "files" in there else "plays" if there else None


def gone() -> bool:
    """Whether the Field is not there to be played: unplugged, off, or showing its files. A look takes less than a millisecond. Only a Mac can tell."""
    return UsbPipe.possible and mode() != "plays"


class UsbPipe:
    """The Field's file interface: one bulk pipe each way. The numbers are places in Apple's IOUSBInterfaceInterface500."""
    possible = sys.platform == "darwin"

    def __init__(self, handle: C.c_void_p):
        self._it, self._in, self._out = handle, 0, 0
        n = _U8(); _call(handle, 19, C.byref(n), types=(_PTR,))
        for pipe in range(1, n.value + 1):
            way, number, kind, size, every = _U8(), _U8(), _U8(), C.c_uint16(), _U8()
            if _call(handle, 26, pipe, *(C.byref(x) for x in (way, number, kind, size, every)), types=(_U8, _PTR, _PTR, _PTR, _PTR, _PTR)) == 0 and kind.value == 2:
                if way.value:
                    self._in, self.packet = pipe, size.value
                else:
                    self._out = pipe
        if not self._in or not self._out:
            self.close(); raise FileModeError("the Field's file interface has no pipes to read and write")
        self._buffer = C.create_string_buffer(PIECE)

    @classmethod
    def find(cls) -> "UsbPipe | None":
        """The Field's file interface, or None while it is not in a file mode (or shows a disk, which macOS itself holds)."""
        for service, product, kind in _interfaces():
            if product != SHOWS_FILES or kind not in (6, 255):
                continue
            io, cf = _iokit()
            uuid = lambda text: _Uuid((C.c_ubyte * 16)(*bytes.fromhex(text)))
            plug, handle, score = _PTR(), _PTR(), C.c_int32()
            if io.IOCreatePlugInInterfaceForService(service, cf.CFUUIDCreateFromUUIDBytes(None, uuid(_USER_CLIENT)), cf.CFUUIDCreateFromUUIDBytes(None, uuid(_PLUG_IN)), C.byref(plug), C.byref(score)) or not plug:
                continue
            _call(plug, 1, uuid(_INTERFACE_500), C.byref(handle), types=(_Uuid, _PTR)); _call(plug, 3)
            if not handle:
                continue
            code = _call(handle, 8) & 0xFFFFFFFF
            if code:
                _call(handle, 3)
                raise FileModeError("another program is reading the Field's files (Field Kit?): close it and try again" if code == 0xE00002C5 else f"the Mac could not open the Field's file interface ({code:08x})")
            return cls(handle)
        return None

    def write(self, data: bytes, ms: int = 10000) -> None:
        for at in range(0, len(data), 1 << 20):
            piece = data[at:at + (1 << 20)]
            code = _call(self._it, 40, self._out, piece, len(piece), ms, 6 * ms, types=(_U8, C.c_char_p, _U32, _U32, _U32)) & 0xFFFFFFFF
            if code:
                raise Stalled(f"the Field took no more data ({code:08x})")
        if data and len(data) % self.packet == 0:       # a transfer ends with a short packet, if need be an empty one
            _call(self._it, 40, self._out, b"", 0, ms, ms, types=(_U8, C.c_char_p, _U32, _U32, _U32))

    def read(self, ms: int = 10000) -> bytes:
        size = _U32(PIECE)
        code = _call(self._it, 39, self._in, self._buffer, C.byref(size), ms, 6 * ms, types=(_U8, _PTR, _PTR, _U32, _U32)) & 0xFFFFFFFF
        if code:
            raise Stalled(f"the Field stopped answering ({code:08x})")
        return self._buffer.raw[:size.value]

    def cancel(self, transaction: int) -> bool:
        """End a transfer that got stuck: the cancel request of the USB still image class, then its status request until the Field is ready again."""
        number = _U8(); _call(self._it, 17, C.byref(number), types=(_PTR,))

        def ask(kind: int, request: int, data) -> int:
            r = _Request(kind, request, 0, number.value, C.sizeof(data), C.cast(data, _PTR), 0, 2000, 2000)
            return _call(self._it, 37, 0, C.byref(r), types=(_U8, _PTR))
        _call(self._it, 45, self._in, types=(_U8,))
        if ask(0x21, 0x64, C.create_string_buffer(struct.pack("<HI", 0x4001, transaction), 6)):
            return False
        state = C.create_string_buffer(20)
        for _ in range(20):
            if ask(0xA1, 0x67, state):
                return False
            if struct.unpack("<H", state.raw[2:4])[0] == OK:
                break
            time.sleep(0.1)
        try:
            while self.read(300):
                pass
        except Stalled:                 # nothing left in the pipe, as it should be
            _call(self._it, 45, self._in, types=(_U8,))
        return True

    def close(self) -> None:
        if self._it:
            _call(self._it, 9); _call(self._it, 3); self._it = None


# ------------------------------------------------------------------ MTP

@dataclass(frozen=True)
class Entry:
    """A file or folder on the Field."""
    handle: int
    path: str
    size: int
    folder: bool
    changed: str = ""           # YYYYMMDDTHHMMSS by the Field's clock

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]


def _text(value: str) -> bytes:
    raw = value.encode("utf-16-le")
    return bytes([len(raw) // 2 + 1]) + raw + b"\0\0" if value else b"\0"


def _read_text(data: bytes, at: int) -> tuple[str, int]:
    if at >= len(data):
        return "", at
    end = at + 1 + 2 * data[at]
    return data[at + 1:end].decode("utf-16-le", "replace").rstrip("\0"), end


class FieldFiles:
    """One MTP session. Paths are the Field's own, like "synth/slots/3/low end.aif"."""

    def __init__(self, pipe, cancel=None):
        self._pipe, self._left, self._id, self._cancel, self._patience = pipe, b"", 0, cancel, 4000
        self._inside: dict[str, list[Entry]] = {}
        self.moved = 0                  # bytes of files so far, either way
        try:
            try:
                code = self._ask(OPEN, 1, first=True)[0]
            except Stalled:             # what a visit that was cut off has left in the pipe comes first
                self._left = b""; self._pipe.cancel(0)
                code = self._ask(OPEN, 1, first=True)[0]
            if code not in (OK, SESSION_OPEN):
                raise FileModeError(f"the Field opened no file session ({code:04x})")
            self._patience, stores = 10000, self._must("list its storage", STORAGES)[0]
            if len(stores) < 8:
                raise FileModeError("the Field lists no storage")
            self._store = struct.unpack("<II", stores[:8])[1]
        except BaseException:
            self.close()                # it leaves its file mode when it is told that the session is over
            raise

    # -- one operation

    def _container(self) -> tuple[int, int, int, bytes]:
        """The next container that comes in, as kind, code, transaction and content."""
        while len(self._left) < 12:
            self._left += self._pipe.read(self._patience)
        size, kind, code, transaction = struct.unpack("<IHHI", self._left[:12]); parts, have = [self._left], len(self._left)
        if size < 12:                   # no answer begins like this: the rest of a file, and where that is silent it says 0
            self._left = b""
            raise Stalled("the Field sent something that is no answer")
        while have < size:
            more = self._pipe.read(self._patience); parts.append(more); have += len(more)
        whole = b"".join(parts); self._left = whole[size:]
        return kind, code, transaction, whole[12:size]

    def _ask(self, operation: int, *params: int, data: bytes | None = None, first: bool = False) -> tuple[int, bytes, tuple[int, ...]]:
        self._id = 0 if first else self._id + 1
        self._pipe.write(struct.pack(f"<IHHI{len(params)}I", 12 + 4 * len(params), 1, operation, self._id, *params))
        if data is not None:
            self._pipe.write(struct.pack("<IHHI", 12 + len(data), 2, operation, self._id) + data)
        content = b""
        while True:
            kind, code, transaction, body = self._container()
            if transaction != self._id:         # what is left of an operation that was cut off
                continue
            if kind == 2:
                content = body
            elif kind == 3:
                return code, content, struct.unpack(f"<{len(body) // 4}I", body[:len(body) // 4 * 4])

    def _must(self, what: str, operation: int, *params: int, data: bytes | None = None) -> tuple[bytes, tuple[int, ...]]:
        try:
            code, content, answer = self._ask(operation, *params, data=data)
        except BaseException as e:      # a stall, or the caller has had enough: the Field must not be left waiting in the middle
            self._left = b""; free = self._pipe.cancel(self._id)
            if not isinstance(e, Stalled):
                raise
            raise Stalled(f"{e} when asked to {what}" + ("" if free else "; it did not take the cancel request either")) from e
        if code != OK:
            raise FileModeError(f"the Field refused to {what}: {REFUSALS.get(code, f'code {code:04x}')}")
        return content, answer

    # -- what is there

    def inside(self, folder: str = "") -> list[Entry]:
        """The files and folders right in a folder, or at the top. A folder is listed when it is first asked for."""
        if folder not in self._inside:
            parent, found = self.at(folder).handle if folder else ROOT, []
            raw = self._must(f"list {folder or 'its folders'}", HANDLES, self._store, 0, parent)[0]
            for handle in struct.unpack(f"<{struct.unpack('<I', raw[:4])[0]}I", raw[4:]):
                info = self._must("describe a file", INFO, handle)[0]
                name, end = _read_text(info, 52); _, end = _read_text(info, end)
                found.append(Entry(handle, f"{folder}/{name}".lstrip("/"), struct.unpack("<I", info[8:12])[0], struct.unpack("<H", info[4:6])[0] == FOLDER, _read_text(info, end)[0]))
            self._inside[folder] = found
        return self._inside[folder]

    def at(self, path: str) -> Entry:
        for e in self.inside(path.rpartition("/")[0]):
            if e.path == path:
                return e
        raise FileNotFoundError(f"the Field has no {path!r}")

    # -- reading and writing

    def read(self, path: str, only: int | None = None) -> bytes:
        """A sound's file, or its first bytes only, in pieces. Asked for whole files, the Field stopped in the middle of a kit, and
        after ten of them it crashed (2026-12-22); in pieces it never has. A tape's track would take minutes."""
        e = self.at(path); parts, got, size = [], 0, min(e.size, only or e.size)
        while got < size:
            check(self._cancel)
            parts.append(self._must(f"send {path}", PARTIAL, e.handle, got, min(PIECE, size - got))[0]); got += len(parts[-1]); self.moved += len(parts[-1])
            if not parts[-1]:
                raise FileModeError(f"{path} ended after {got} of {e.size} bytes")
        return b"".join(parts)

    def put(self, folder: str, name: str, data: bytes) -> None:
        """Write a file into a folder. In a sound slot it takes the place of the one there, which must not be read again on this visit."""
        check(self._cancel)             # not later: half a file would be all the Field has
        kind = FORMATS.get(name[name.rfind("."):].lower(), 0x3000); parent = self.at(folder).handle
        about = struct.pack("<IHHIHIIIIIIIHII", self._store, kind, 0, len(data), 0, 0, 0, 0, 0, 0, 0, parent, 0, 0, 0) + _text(name) + _text("") + _text(time.strftime("%Y%m%dT%H%M%S")) + _text("")
        self._must(f"take {folder}/{name}", SEND_INFO, self._store, parent, data=about)
        self._must(f"store {folder}/{name}", SEND, data=data); self.moved += len(data)
        self._inside[folder] = []

    def close(self) -> None:
        """End the session. The Field goes back to its normal mode by itself, within about a second."""
        try:
            self._ask(CLOSE)
        except Stalled:                 # it may be gone before it has answered
            pass
        finally:
            self._pipe.close()
