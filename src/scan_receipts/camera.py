from __future__ import annotations

import json
import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

try:
    import cv2
except (
    ImportError
):  # A clear startup error is preferable to an obscure attribute error.
    cv2 = None  # type: ignore[assignment]

from .models import (
    AppSettings,
    CameraCapability,
    CameraDescriptor,
    DetectionMetrics,
    DetectorState,
    FramePacket,
)

log = logging.getLogger(__name__)

# CLAUDE CODE: creating, configuring and releasing a VideoCapture is not safe
# while another thread does the same - even on a different index. Media
# Foundation then corrupts the heap (0xc0000374) or faults inside OpenCV, which
# is how a preview closing on one thread and enumeration on the GUI thread took
# the process down. Every device open, release and probe goes through this lock.
# Reading frames does not: each source reads only from its own handle.
DEVICE_LOCK = threading.Lock()


class CameraError(RuntimeError):
    pass


class FrameSource(ABC):
    descriptor: CameraDescriptor

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def read(self) -> FramePacket | None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def capabilities(self) -> list[CameraCapability]: ...

    @property
    @abstractmethod
    def fps(self) -> float: ...

    @property
    def is_replay(self) -> bool:
        return False

    # CURSOR: optional hardware hooks, not abstract - sources without camera
    # controls (replay, video file) inherit the no-op deliberately.
    def lock_controls(self) -> None:  # noqa: B027
        """Hold focus, exposure and white balance where they are; default no-op."""

    def boost_low_light(self) -> bool:
        """Brighten a receipt that is too dark. True when the camera was changed."""
        return False

    def lower_exposure(self) -> bool:
        """Darken the picture by one step. False when it cannot go any darker."""
        return False


class CameraTuner:
    """Set exposure and focus from the first receipts, then lock them.

    The empty desk is no guide to either: a lens cannot focus on bare black, and
    exposing for it washes the paper out.
    """

    STEP_SECONDS = 0.3
    OVEREXPOSED_SHARE = 0.02
    DARK_PAPER = 70.0

    def __init__(self, source: FrameSource) -> None:
        self.source = source
        self._locked = False
        self._boosted = False
        self._darkest = False
        self._last_step = -math.inf

    def observe(self, metrics: DetectionMetrics) -> str | None:
        """React to one reading of the page; returns a notice for the operator."""
        if self.source.is_replay or metrics.state not in (
            DetectorState.SETTLING,
            DetectorState.CAPTURED,
        ):
            return None
        if metrics.overexposed > self.OVEREXPOSED_SHARE:
            return self._turn_down(metrics.timestamp)
        if metrics.state != DetectorState.CAPTURED:
            return None
        if metrics.paper_level < self.DARK_PAPER and not self._boosted:
            self._boosted = True
            if self.source.boost_low_light():
                return "The receipt is dark - camera brightness raised."
            return "The receipt is dark - add light if photos stay dim."
        if not self._locked:
            self._locked = True
            log.info("Locking the camera controls on the first receipt")
            self.source.lock_controls()
        return None

    def _turn_down(self, now: float) -> str | None:
        if self._darkest or now - self._last_step < self.STEP_SECONDS:
            return None
        self._last_step = now
        if self.source.lower_exposure():
            return None
        self._darkest = True
        return "The receipt is washed out - move the lamp aside or dim it."


def require_opencv() -> None:
    if cv2 is None:
        raise CameraError("OpenCV is not installed. Run: pip install -e .")


class OpenCVSource(FrameSource):
    _PROPERTIES: ClassVar[dict[str, str]] = {
        "autofocus": "CAP_PROP_AUTOFOCUS",
        "focus": "CAP_PROP_FOCUS",
        "auto_exposure": "CAP_PROP_AUTO_EXPOSURE",
        "exposure": "CAP_PROP_EXPOSURE",
        "auto_white_balance": "CAP_PROP_AUTO_WB",
        "white_balance": "CAP_PROP_WB_TEMPERATURE",
        "brightness": "CAP_PROP_BRIGHTNESS",
        "contrast": "CAP_PROP_CONTRAST",
        "zoom": "CAP_PROP_ZOOM",
    }
    SLOW_FRACTION = 0.6

    def __init__(
        self,
        camera_index: int,
        settings: AppSettings,
        name: str | None = None,
        backend: int | None = None,
    ) -> None:
        self.camera_index = camera_index
        self.settings = settings
        self.backend = backend
        backend_name = _backend_label(backend)
        self.descriptor = CameraDescriptor(
            id=f"camera:{backend or 0}:{camera_index}",
            name=name or f"Camera {camera_index + 1}",
            backend=f"OpenCV / {backend_name}",
        )
        self._capture: Any | None = None
        self._opened_at = 0.0
        self._meter = FrameRateMeter()
        self._reported_fps = 0.0
        self._delivered_format = "unknown"
        self._exposure: int | None = None

    def open(self) -> None:
        require_opencv()
        with DEVICE_LOCK:
            self._open_device()
        self._meter = FrameRateMeter()

    def _open_device(self) -> None:
        backend = self.backend
        if backend is None:
            backend = cv2.CAP_MSMF if hasattr(cv2, "CAP_MSMF") else cv2.CAP_ANY
        log.info(
            "Opening %s (index %s) at %sx%s @ %s fps",
            self.descriptor.name,
            self.camera_index,
            self.settings.camera_width,
            self.settings.camera_height,
            self.settings.camera_fps,
        )
        capture = self._attempt(backend, compressed=True)
        if capture is None:
            log.error("Could not open %s", self.descriptor.name)
            raise CameraError(f"Could not open {self.descriptor.name}")
        self._capture = capture
        self._exposure = None
        self._opened_at = time.monotonic()
        self._reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
        self._delivered_format = _fourcc_name(capture.get(cv2.CAP_PROP_FOURCC))
        log.info(
            "%s delivers %sx%s @ %s fps as %s",
            self.descriptor.name,
            capture.get(cv2.CAP_PROP_FRAME_WIDTH),
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
            self._reported_fps,
            self._delivered_format,
        )
        self._apply_controls()

    def _attempt(self, backend: int, compressed: bool) -> Any | None:
        """Open the device once, or None when it will not open at all.

        CLAUDE CODE: a USB webcam defaults to uncompressed YUY2, whose 1080p mode
        often runs at 3 fps (USB 2.0 cannot carry more), while its MJPG mode does
        30. Teams and Zoom look fine on the same camera because they ask for MJPG.
        OpenCV's DirectShow backend renegotiates the format on every width,
        height or fps change, so MJPG has to be requested last: requested first,
        it was silently replaced by YUY2 at 2.7 fps on an EC1 Ultra webcam.

        Nothing is read here. Probing with read() during open cost an access
        violation inside OpenCV, and a device that takes the format and then
        delivers nothing already degrades safely: the worker's read loop gives
        up and reports the source unavailable.
        """
        # CLAUDE CODE: every set() below is best-effort. A driver is entitled to
        # ignore a property, and the resolution it actually chose is read back
        # and logged rather than assumed.
        capture = cv2.VideoCapture(self.camera_index, backend)
        if not capture.isOpened():
            capture.release()
            return None
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.camera_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.camera_height)
        capture.set(cv2.CAP_PROP_FPS, self.settings.camera_fps)
        if compressed and hasattr(cv2, "CAP_PROP_FOURCC"):
            try:
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                # CLAUDE CODE: some drivers raise rather than answer no, and
                # OpenCV surfaces it as "Unknown C++ exception". MJPG is an
                # optimisation; losing the camera over it is not a trade worth
                # making, so the device keeps whatever format it chose.
                log.warning(
                    "%s refused MJPG, keeping its own format",
                    self.descriptor.name,
                    exc_info=True,
                )
        if hasattr(cv2, "CAP_PROP_AUTOFOCUS"):
            capture.set(cv2.CAP_PROP_AUTOFOCUS, 1 if self.settings.autofocus else 0)
        return capture

    def _apply_controls(self) -> None:
        if self._capture is None:
            return
        for name, value in self.settings.camera_controls.items():
            property_name = self._PROPERTIES.get(name)
            if property_name and hasattr(cv2, property_name):
                self._capture.set(getattr(cv2, property_name), value)

    def lock_controls(self) -> None:
        if self._capture is None:
            return
        if self.settings.focus_lock and hasattr(cv2, "CAP_PROP_AUTOFOCUS"):
            self._capture.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        if self.settings.exposure_lock and hasattr(cv2, "CAP_PROP_AUTO_EXPOSURE"):
            # CURSOR: MSMF/DirectShow drivers differ (0.25 vs 0); best-effort.
            self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        if self.settings.white_balance_lock and hasattr(cv2, "CAP_PROP_AUTO_WB"):
            self._capture.set(cv2.CAP_PROP_AUTO_WB, 0)

    def boost_low_light(self) -> bool:
        if self._capture is None:
            return False
        if self.settings.low_light_mode != "smooth":
            log.info(
                "%s scene is dark; low-light mode is %r, so auto exposure is kept",
                self.descriptor.name,
                self.settings.low_light_mode,
            )
            return False
        ranges = self._control_ranges()
        # CLAUDE CODE: smoothness wins over brightness. An exposure longer than
        # one frame period caps the frame rate (an EC1 webcam fell to 15 fps on
        # auto in a dim room), so exposure is set to the longest that still fits
        # a frame and the brightness is made up with gain, which costs noise
        # instead. The driver's "current" exposure is not used: while auto is on
        # it reports a stale value, and stepping up from it made frames darker.
        fps = self._reported_fps or self.settings.camera_fps
        exposure = ranges.get("exposure")
        if exposure is not None:
            target = min(exposure.maximum, _exposure_ceiling(fps))
            self._set_exposure(target)
            log.info(
                "%s exposure fixed at %s, the longest that keeps %.0f fps",
                self.descriptor.name,
                target,
                fps,
            )
        gain = ranges.get("gain")
        if gain is not None and gain.maximum > gain.current:
            self._capture.set(cv2.CAP_PROP_GAIN, float(gain.maximum))
            log.info(
                "%s gain %s -> %s", self.descriptor.name, gain.current, gain.maximum
            )
        if exposure is None and gain is None:
            log.info(
                "%s exposes no exposure or gain control; low light left as is",
                self.descriptor.name,
            )
            return False
        return True

    def lower_exposure(self) -> bool:
        if self._capture is None:
            return False
        exposure = self._control_ranges().get("exposure")
        if exposure is None:
            log.info("%s exposes no exposure control", self.descriptor.name)
            return False
        # The value auto exposure chose cannot be read back, so the first step
        # starts from the longest exposure that keeps the frame rate.
        current = self._exposure
        if current is None:
            fps = self._reported_fps or self.settings.camera_fps
            current = min(exposure.maximum, _exposure_ceiling(fps))
        if current <= exposure.minimum:
            return False
        self._set_exposure(current - 1)
        log.info("%s exposure lowered to %s", self.descriptor.name, current - 1)
        return True

    def _set_exposure(self, value: int) -> None:
        self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        self._capture.set(cv2.CAP_PROP_EXPOSURE, float(value))
        self._exposure = value

    def _control_ranges(self) -> dict[str, Any]:
        try:
            from .dshow_controls import control_ranges

            return control_ranges(self.descriptor.name)
        except Exception:
            log.debug("DirectShow control ranges unavailable", exc_info=True)
            return {}

    def read(self) -> FramePacket | None:
        if self._capture is None:
            raise CameraError("Source is not open")
        ok, frame = self._capture.read()
        if not ok:
            self._meter.failed()
            return None
        now = time.monotonic()
        if self._meter.frame(now):
            self._log_frame_rate(f"in its first {self._meter.elapsed:.0f}s")
        return FramePacket(timestamp=now, frame=frame)

    def _log_frame_rate(self, span: str) -> None:
        """Log the frame rate the camera really delivers.

        CLAUDE CODE: the fps the driver reports is only what was negotiated. A
        USB webcam sending uncompressed 1080p cannot fit it through USB 2.0 and
        quietly delivers a fraction, so only frames counted over time show it.
        """
        rate = self._meter.rate()
        if rate is None:
            return
        slow = self._reported_fps > 0 and rate < self.SLOW_FRACTION * self._reported_fps
        log.log(
            logging.WARNING if slow else logging.INFO,
            "%s measured %.1f fps %s as %s (driver reports %.1f fps, %s failed reads)%s",
            self.descriptor.name,
            rate,
            span,
            self._delivered_format,
            self._reported_fps,
            self._meter.failed_reads,
            " - far below what the driver reports" if slow else "",
        )

    def close(self) -> None:
        if self._capture is not None:
            self._log_frame_rate(f"over {self._meter.elapsed:.0f}s")
            log.info("Closing %s", self.descriptor.name)
            with DEVICE_LOCK:
                self._capture.release()
            self._capture = None

    @property
    def fps(self) -> float:
        if self._capture is None:
            return float(self.settings.camera_fps)
        measured = self._capture.get(cv2.CAP_PROP_FPS)
        return measured if measured > 0 else float(self.settings.camera_fps)

    def capabilities(self) -> list[CameraCapability]:
        if self._capture is None:
            return []
        capabilities = []
        for name, constant in self._PROPERTIES.items():
            if not hasattr(cv2, constant):
                capabilities.append(CameraCapability(name, False))
                continue
            value = float(self._capture.get(getattr(cv2, constant)))
            capabilities.append(CameraCapability(name, value != -1.0, value=value))
        capabilities.extend(
            [
                CameraCapability(
                    "width", True, self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)
                ),
                CameraCapability(
                    "height", True, self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
                ),
                CameraCapability("fps", True, self._capture.get(cv2.CAP_PROP_FPS)),
            ]
        )
        try:
            from .dshow_controls import control_ranges, merge_capabilities

            capabilities = merge_capabilities(
                capabilities, control_ranges(self.descriptor.name)
            )
        except Exception:
            log.debug("DirectShow capabilities unavailable", exc_info=True)
        return capabilities


class VideoFileSource(FrameSource):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.descriptor = CameraDescriptor(
            id=f"video:{self.path}",
            name=f"Replay: {self.path.name}",
            backend="OpenCV video replay",
            kind="video",
        )
        self._capture: Any | None = None
        self._fps = 30.0
        self._start_wall = 0.0
        self._first_media = 0.0

    @property
    def is_replay(self) -> bool:
        return True

    def open(self) -> None:
        require_opencv()
        log.info("Opening video file %s", self.path)
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            log.error("Could not open video %s", self.path)
            raise CameraError(f"Could not open video: {self.path}")
        self._capture = capture
        self._fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        self._start_wall = time.monotonic()
        self._first_media = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    def read(self) -> FramePacket | None:
        if self._capture is None:
            raise CameraError("Source is not open")
        ok, frame = self._capture.read()
        if not ok:
            return None
        media_time = self._capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        target = self._start_wall + max(0.0, media_time - self._first_media)
        remaining = target - time.monotonic()
        if remaining > 0:
            time.sleep(min(remaining, 1.0 / max(self._fps, 1.0)))
        return FramePacket(timestamp=time.monotonic(), frame=frame)

    def close(self) -> None:
        if self._capture is not None:
            log.info("Closing video file %s", self.path)
            self._capture.release()
            self._capture = None

    @property
    def fps(self) -> float:
        return self._fps

    def capabilities(self) -> list[CameraCapability]:
        if self._capture is None:
            return []
        return [
            CameraCapability(
                "width", True, self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            ),
            CameraCapability(
                "height", True, self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            ),
            CameraCapability("fps", True, self._fps),
        ]


def _exposure_ceiling(fps: float) -> int:
    """Longest exposure that still fits one frame at `fps`.

    DirectShow exposure is log2 seconds: -5 is 1/32 s, short enough for 30 fps.
    """
    return math.floor(math.log2(1.0 / max(1.0, fps)))


class FrameRateMeter:
    """Counts the frames a source actually delivers."""

    def __init__(self, window_seconds: float = 5.0) -> None:
        self.window_seconds = window_seconds
        self.failed_reads = 0
        self._frames = 0
        self._first: float | None = None
        self._last: float | None = None
        self._window_reported = False

    def frame(self, now: float) -> bool:
        """Count one frame. True exactly once, when the first window is complete."""
        if self._first is None:
            self._first = now
        self._frames += 1
        self._last = now
        if not self._window_reported and now - self._first >= self.window_seconds:
            self._window_reported = True
            return True
        return False

    def failed(self) -> None:
        self.failed_reads += 1

    @property
    def elapsed(self) -> float:
        if self._first is None or self._last is None:
            return 0.0
        return self._last - self._first

    def rate(self) -> float | None:
        """Frames per second between the first and last frame, or None if unknown."""
        if self._frames < 2 or self.elapsed <= 0:
            return None
        return (self._frames - 1) / self.elapsed


def _fourcc_name(value: float) -> str:
    """The four character code a device reports, as text."""
    code = int(value)
    if code <= 0:
        return "unknown"
    name = "".join(chr((code >> shift) & 0xFF) for shift in (0, 8, 16, 24))
    return name if name.isprintable() else "unknown"


def _backend_label(backend: int | None) -> str:
    if cv2 is None or backend in (None, getattr(cv2, "CAP_ANY", 0)):
        return "Automatic backend"
    labels = {
        getattr(cv2, "CAP_MSMF", -1): "Media Foundation",
        getattr(cv2, "CAP_DSHOW", -2): "DirectShow",
    }
    return labels.get(backend, f"Backend {backend}")


def windows_camera_names() -> list[str]:
    """DirectShow display names, indexed like OpenCV's CAP_DSHOW."""
    from .dshow_controls import video_input_names

    names = video_input_names()
    if not names:
        log.warning("Could not read DirectShow camera names")
    return names


def enumerate_cameras(
    settings: AppSettings, maximum: int = 10
) -> list[CameraDescriptor]:
    """Probe Windows camera indexes. No resolution or device-type assumptions are made."""
    if cv2 is None:
        return []
    found: list[CameraDescriptor] = []
    names = windows_camera_names()
    backends = []
    if hasattr(cv2, "CAP_MSMF"):
        backends.append(cv2.CAP_MSMF)
    if hasattr(cv2, "CAP_DSHOW"):
        backends.append(cv2.CAP_DSHOW)
    if not backends:
        backends.append(cv2.CAP_ANY)
    logging = getattr(getattr(cv2, "utils", None), "logging", None)
    previous_log_level = logging.getLogLevel() if logging else None
    if logging:
        logging.setLogLevel(logging.LOG_LEVEL_ERROR)
    try:
        for index in range(maximum):
            for backend in dict.fromkeys(backends):
                with DEVICE_LOCK:
                    capture = cv2.VideoCapture(index, backend)
                    opened = capture.isOpened()
                    capture.release()
                if opened:
                    found.append(
                        CameraDescriptor(
                            id=f"camera:{backend}:{index}",
                            name=names[index]
                            if index < len(names)
                            else f"Camera {index + 1}",
                            backend=f"OpenCV / {_backend_label(backend)}",
                        )
                    )
                    break
    finally:
        if logging and previous_log_level is not None:
            logging.setLogLevel(previous_log_level)
    return found


def descriptor_source(
    descriptor: CameraDescriptor, settings: AppSettings
) -> OpenCVSource:
    """Create a source that retains the backend which discovered the device."""
    parts = descriptor.id.split(":")
    if len(parts) == 3:
        backend, index = int(parts[1]), int(parts[2])
    else:  # Read older descriptors defensively.
        backend, index = None, int(parts[-1])
    return OpenCVSource(index, settings, descriptor.name, backend)


class SegmentedRecorder:
    """Short MJPEG AVI segments keep completed video readable after a crash."""

    def __init__(self, folder: Path, fps: float, segment_seconds: float = 60.0) -> None:
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.fps = max(1.0, fps)
        self.segment_seconds = segment_seconds
        self._writer: Any | None = None
        self._segment_started = 0.0
        existing = []
        for path in self.folder.glob("segment_*.avi"):
            try:
                existing.append(int(path.stem.rsplit("_", 1)[1]))
            except ValueError:
                log.debug("Ignoring unnumbered segment %s", path)
                continue
        self._sequence = max(existing, default=0)
        self.paths: list[Path] = []
        self._index_file = (self.folder / "frame_index.jsonl").open(
            "a", encoding="utf-8", buffering=1
        )
        self._frame_in_segment = 0

    def write(self, packet: FramePacket) -> None:
        require_opencv()
        height, width = packet.frame.shape[:2]
        if (
            self._writer is None
            or packet.timestamp - self._segment_started >= self.segment_seconds
        ):
            self._close_writer()
            self._sequence += 1
            path = self.folder / f"segment_{self._sequence:04d}.avi"
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                self.fps,
                (width, height),
            )
            if not writer.isOpened():
                writer.release()
                raise CameraError(f"Could not create recording segment: {path}")
            self._writer = writer
            self._segment_started = packet.timestamp
            self._frame_in_segment = 0
            self.paths.append(path)
        self._writer.write(packet.frame)
        self._index_file.write(
            json.dumps(
                {
                    "segment": self._sequence,
                    "frame": self._frame_in_segment,
                    "timestamp": packet.timestamp,
                }
            )
            + "\n"
        )
        self._frame_in_segment += 1

    def _close_writer(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def close(self) -> None:
        self._close_writer()
        if not self._index_file.closed:
            self._index_file.close()
