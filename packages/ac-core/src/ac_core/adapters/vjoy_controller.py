from __future__ import annotations

from dataclasses import dataclass
import os
import time

try:
    import pyvjoy
except ImportError:
    pyvjoy = None

import ctypes


VJOY_AXIS_MAX = 32767

# Windows Keyboard Codes (Virtual-Key and Scan Codes)
VK_LCTRL = 0x11
VK_Y = 0x59
VK_N = 0x4E

SC_LCTRL = 0x1D
SC_Y = 0x15
SC_N = 0x31

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002

class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]

class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]

class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]

class INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", KEYBDINPUT),
        ("mi", MOUSEINPUT),
        ("hi", HARDWAREINPUT),
    ]

class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("union", INPUT_UNION),
    ]

def _press_key(vk_code: int, scan_code: int) -> None:
    if os.name != "nt":
        return
    extra = ctypes.c_ulong(0)
    ii_ = INPUT_UNION()
    ii_.ki = KEYBDINPUT(vk_code, scan_code, 0, 0, ctypes.pointer(extra))
    x = INPUT(INPUT_KEYBOARD, ii_)
    ctypes.windll.user32.SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))

def _release_key(vk_code: int, scan_code: int) -> None:
    if os.name != "nt":
        return
    extra = ctypes.c_ulong(0)
    ii_ = INPUT_UNION()
    ii_.ki = KEYBDINPUT(vk_code, scan_code, KEYEVENTF_KEYUP, 0, ctypes.pointer(extra))
    x = INPUT(INPUT_KEYBOARD, ii_)
    ctypes.windll.user32.SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))

def _send_key_combination(vk_mod: int, sc_mod: int, vk_key: int, sc_key: int, press_sec: float = 0.25) -> None:
    _press_key(vk_mod, sc_mod)
    time.sleep(0.05)
    _press_key(vk_key, sc_key)
    time.sleep(press_sec)
    _release_key(vk_key, sc_key)
    time.sleep(0.05)
    _release_key(vk_mod, sc_mod)
def _focus_ac() -> bool:
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes
    
    user32 = ctypes.windll.user32
    
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    
    EnumWindows = user32.EnumWindows
    EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
    EnumWindows.restype = wintypes.BOOL
    
    GetWindowTextW = user32.GetWindowTextW
    GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    GetWindowTextW.restype = ctypes.c_int
    
    GetWindowTextLengthW = user32.GetWindowTextLengthW
    GetWindowTextLengthW.argtypes = [wintypes.HWND]
    GetWindowTextLengthW.restype = ctypes.c_int
    
    IsWindowVisible = user32.IsWindowVisible
    IsWindowVisible.argtypes = [wintypes.HWND]
    IsWindowVisible.restype = wintypes.BOOL
    
    SetForegroundWindow = user32.SetForegroundWindow
    SetForegroundWindow.argtypes = [wintypes.HWND]
    SetForegroundWindow.restype = wintypes.BOOL
    
    ShowWindow = user32.ShowWindow
    ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    ShowWindow.restype = wintypes.BOOL

    found_hwnd = []

    def foreach_window(hwnd, lParam):
        if IsWindowVisible(hwnd):
            length = GetWindowTextLengthW(hwnd)
            if length > 0:
                buff = ctypes.create_unicode_buffer(length + 1)
                GetWindowTextW(hwnd, buff, length + 1)
                title = buff.value
                if "Assetto Corsa" in title:
                    found_hwnd.append(hwnd)
                    return False  # Stop enumeration
        return True

    cb = WNDENUMPROC(foreach_window)
    EnumWindows(cb, 0)

    if found_hwnd:
        hwnd = found_hwnd[0]
        ShowWindow(hwnd, 9)  # SW_RESTORE (9)
        time.sleep(0.2)
        SetForegroundWindow(hwnd)
        return True
    return False


@dataclass(frozen=True)
class Action:
    steering: float
    throttle: float
    brake: float = 0.0
    handbrake: float = 0.0
    shift_up: bool = False
    shift_down: bool = False


@dataclass(frozen=True)
class VJoyConfig:
    device_id: int = 1
    steering_axis: int = 0x32
    throttle_axis: int = 0x35
    brake_axis: int = 0x34
    handbrake_axis: int | None = None
    shift_up_button_id: int = 2
    shift_down_button_id: int = 1
    reset_button_id: int = 8
    reset_button_secondary_id: int = 7
    reset_press_ms: int = 80
    reset_cooldown_ms: int = 300
    invert_steering: bool = False
    use_keyboard_reset: bool = False


class VJoyUnavailableError(RuntimeError):
    pass


class VJoyController:
    def apply_action(self, action: Action) -> None:
        raise NotImplementedError("Implement vJoy axis output in a Windows runtime")

    def trigger_reset(self) -> None:
        raise NotImplementedError("Implement reset button mapping in a Windows runtime")

    def release_all_inputs(self) -> None:
        raise NotImplementedError("Implement full input release in a Windows runtime")


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer: {raw}") from exc


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Environment variable {name} must be a boolean (0/1/true/false): {raw}")


def _clip(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _axis_from_signed(value: float) -> int:
    clipped = _clip(value, -1.0, 1.0)
    normalized = (clipped + 1.0) * 0.5
    return int(round(normalized * VJOY_AXIS_MAX))


def _axis_from_unsigned(value: float) -> int:
    clipped = _clip(value, 0.0, 1.0)
    return int(round(clipped * VJOY_AXIS_MAX))


class PyVJoyController(VJoyController):
    def __init__(self, config: VJoyConfig | None = None) -> None:
        self.config = config or VJoyConfig()
        self._last_reset_monotonic = 0.0

        if os.name != "nt":
            raise VJoyUnavailableError("vJoy is Windows-only")
        if pyvjoy is None:
            raise VJoyUnavailableError("pyvjoy is not installed")

        try:
            self._joystick = pyvjoy.VJoyDevice(self.config.device_id)
        except Exception as exc:
            raise VJoyUnavailableError(f"Failed to open vJoy device {self.config.device_id}: {exc}") from exc

    def apply_action(self, action: Action) -> None:
        steer = -action.steering if self.config.invert_steering else action.steering

        steer_axis = _axis_from_signed(steer)
        throttle_axis = _axis_from_unsigned(action.throttle)
        brake_axis = _axis_from_unsigned(action.brake)

        self._joystick.set_axis(self.config.steering_axis, steer_axis)
        self._joystick.set_axis(self.config.throttle_axis, throttle_axis)
        self._joystick.set_axis(self.config.brake_axis, brake_axis)

        if self.config.handbrake_axis is not None:
            handbrake_axis = _axis_from_unsigned(action.handbrake)
            self._joystick.set_axis(self.config.handbrake_axis, handbrake_axis)

        if self.config.shift_up_button_id is not None:
            self._joystick.set_button(self.config.shift_up_button_id, 1 if action.shift_up else 0)
        if self.config.shift_down_button_id is not None:
            self._joystick.set_button(self.config.shift_down_button_id, 1 if action.shift_down else 0)

    def trigger_reset(self) -> None:
        now = time.monotonic()
        cooldown_sec = self.config.reset_cooldown_ms / 1000.0
        if now - self._last_reset_monotonic < cooldown_sec:
            return

        # Clear any active steering/throttle/brake before resetting
        self.release_all_inputs()

        press_sec = self.config.reset_press_ms / 1000.0

        if self.config.use_keyboard_reset:
            # Automatically bring Assetto Corsa to the foreground
            _focus_ac()
            time.sleep(0.1)

            # Send Ctrl + N to Restart Session
            _send_key_combination(VK_LCTRL, SC_LCTRL, VK_N, SC_N, press_sec)

            # Wait for AC to restart the session and load the grid
            time.sleep(2.5)

            # Send Ctrl + Y to Start/Drive
            _send_key_combination(VK_LCTRL, SC_LCTRL, VK_Y, SC_Y, press_sec)
        else:
            self._joystick.set_button(self.config.reset_button_id, 1)
            try:
                time.sleep(press_sec)
            finally:
                self._joystick.set_button(self.config.reset_button_id, 0)

            # Wait for AC to restart the session and load the grid (typically 1.5 - 3.0 seconds)
            time.sleep(2.5)

            self._joystick.set_button(self.config.reset_button_secondary_id, 1)
            try:
                time.sleep(press_sec)
            finally:
                self._joystick.set_button(self.config.reset_button_secondary_id, 0)

        self._last_reset_monotonic = now

    def release_all_inputs(self) -> None:
        self.apply_action(Action(steering=0.0, throttle=0.0, brake=0.0, handbrake=0.0, shift_up=False, shift_down=False))
        self._joystick.set_button(self.config.reset_button_id, 0)
        self._joystick.set_button(self.config.reset_button_secondary_id, 0)


class NoopVJoyController(VJoyController):
    def apply_action(self, action: Action) -> None:
        _ = action

    def trigger_reset(self) -> None:
        return

    def release_all_inputs(self) -> None:
        return


def load_vjoy_config_from_env() -> VJoyConfig:
    return VJoyConfig(
        device_id=_parse_int_env("AC_VJOY_DEVICE_ID", 1),
        steering_axis=_parse_int_env("AC_VJOY_AXIS_STEER", 0x32),
        throttle_axis=_parse_int_env("AC_VJOY_AXIS_THROTTLE", 0x35),
        brake_axis=_parse_int_env("AC_VJOY_AXIS_BRAKE", 0x34),
        handbrake_axis=(
            _parse_int_env("AC_VJOY_AXIS_HANDBRAKE", 0x33)
            if os.getenv("AC_VJOY_AXIS_HANDBRAKE") is not None
            else None
        ),
        shift_up_button_id=_parse_int_env("AC_VJOY_SHIFT_UP_BUTTON", 2),
        shift_down_button_id=_parse_int_env("AC_VJOY_SHIFT_DOWN_BUTTON", 1),
        reset_button_id=_parse_int_env("AC_VJOY_RESET_BUTTON", 8),
        reset_button_secondary_id=_parse_int_env("AC_VJOY_RESET_BUTTON_SECONDARY", 7),
        reset_press_ms=_parse_int_env("AC_VJOY_RESET_PRESS_MS", 80),
        reset_cooldown_ms=_parse_int_env("AC_VJOY_RESET_COOLDOWN_MS", 300),
        invert_steering=_parse_bool_env("AC_VJOY_INVERT_STEER", False),
        use_keyboard_reset=_parse_bool_env("AC_USE_KEYBOARD_RESET", False),
    )


def create_vjoy_controller(config: VJoyConfig | None = None, fallback_noop: bool = False) -> VJoyController:
    try:
        return PyVJoyController(config=config or load_vjoy_config_from_env())
    except VJoyUnavailableError:
        if fallback_noop:
            return NoopVJoyController()
        raise
