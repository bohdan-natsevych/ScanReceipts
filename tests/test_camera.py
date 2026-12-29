import numpy as np

from scan_receipts.camera import (
    DEVICE_LOCK,
    CameraTuner,
    OpenCVSource,
    enumerate_cameras,
)
from scan_receipts.config import default_settings
from scan_receipts.dshow_controls import ControlRange
from scan_receipts.models import DetectionMetrics, DetectorState

MJPG = 1196444237  # cv2.VideoWriter_fourcc(*"MJPG")


class FakeCapture:
    """Stands in for cv2.VideoCapture, recording the order properties are set."""

    def __init__(self, *, mjpg_delivers: bool = True) -> None:
        self.mjpg_delivers = mjpg_delivers
        self.calls: list[tuple[int, float]] = []
        self.props: dict[int, float] = {
            FakeCv2.CAP_PROP_FRAME_WIDTH: 1920.0,
            FakeCv2.CAP_PROP_FRAME_HEIGHT: 1080.0,
            FakeCv2.CAP_PROP_FPS: 30.0,
            FakeCv2.CAP_PROP_FOURCC: 844715353.0,  # YUY2
        }
        self.released = False
        self.reads = 0

    def isOpened(self) -> bool:  # noqa: N802
        return True

    def set(self, prop: int, value: float) -> bool:
        self.calls.append((prop, value))
        self.props[prop] = value
        return True

    def get(self, prop: int) -> float:
        return self.props.get(prop, 0.0)

    def read(self):
        self.reads += 1
        if self.props.get(FakeCv2.CAP_PROP_FOURCC) == MJPG and not self.mjpg_delivers:
            return False, None
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self) -> None:
        self.released = True


class FakeCv2:
    error = type("error", (Exception,), {})
    CAP_ANY = 0
    CAP_MSMF = 1400
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4
    CAP_PROP_FPS = 5
    CAP_PROP_FOURCC = 6
    CAP_PROP_AUTOFOCUS = 39
    CAP_PROP_AUTO_EXPOSURE = 21
    CAP_PROP_EXPOSURE = 15

    def __init__(self, *, mjpg_delivers: bool = True) -> None:
        self.mjpg_delivers = mjpg_delivers
        self.opened: list[FakeCapture] = []

    def VideoCapture(self, index, backend=None):  # noqa: N802
        capture = FakeCapture(mjpg_delivers=self.mjpg_delivers)
        self.opened.append(capture)
        return capture

    @staticmethod
    def VideoWriter_fourcc(*code):  # noqa: N802
        return MJPG


def camera_source(monkeypatch, *, mjpg_delivers: bool = True):
    fake = FakeCv2(mjpg_delivers=mjpg_delivers)
    monkeypatch.setattr("scan_receipts.camera.cv2", fake)
    settings = default_settings()
    return OpenCVSource(0, settings, name="Test camera"), fake


def test_a_usb_camera_is_asked_for_mjpg_after_its_resolution(monkeypatch) -> None:
    """DirectShow renegotiated YUY2 on any later size or fps change."""
    source, fake = camera_source(monkeypatch)

    source.open()

    capture = fake.opened[0]
    order = [prop for prop, _value in capture.calls]
    assert FakeCv2.CAP_PROP_FOURCC in order, "MJPG must be requested"
    assert capture.props[FakeCv2.CAP_PROP_FOURCC] == MJPG
    fourcc = order.index(FakeCv2.CAP_PROP_FOURCC)
    for prop in (
        FakeCv2.CAP_PROP_FRAME_WIDTH,
        FakeCv2.CAP_PROP_FRAME_HEIGHT,
        FakeCv2.CAP_PROP_FPS,
    ):
        assert order.index(prop) < fourcc, "the format must be requested last"


def test_opening_a_camera_never_reads_a_frame(monkeypatch) -> None:
    """Probing with read() during open cost an access violation inside OpenCV."""
    source, fake = camera_source(monkeypatch)

    source.open()

    assert fake.opened[0].reads == 0, "open() must not pull frames from the device"


def test_a_camera_that_refuses_mjpg_still_opens(monkeypatch) -> None:
    source, fake = camera_source(monkeypatch, mjpg_delivers=False)

    source.open()

    assert len(fake.opened) == 1, "one open, no retry storm on the same device"
    assert source.read() is None


def test_a_driver_that_rejects_the_format_does_not_lose_the_camera(monkeypatch) -> None:
    """cv2.set can raise on its own; her log shows exactly this from _attempt."""
    source, fake = camera_source(monkeypatch)
    capture = None

    original = FakeCapture.set

    def explode_on_fourcc(self, prop, value):
        if prop == FakeCv2.CAP_PROP_FOURCC:
            raise FakeCv2.error("Unknown C++ exception from OpenCV code")
        return original(self, prop, value)

    monkeypatch.setattr(FakeCapture, "set", explode_on_fourcc)

    source.open()

    capture = fake.opened[0]
    assert not capture.released, "a refused format must not cost us the camera"
    assert capture.props[FakeCv2.CAP_PROP_FRAME_WIDTH] == 1920


def test_every_device_open_release_and_probe_holds_the_device_lock(
    monkeypatch,
) -> None:
    """Concurrent open/release on two threads corrupted the heap inside MSMF."""
    source, fake = camera_source(monkeypatch)
    held: list[tuple[str, bool]] = []
    original_capture = fake.VideoCapture
    original_release = FakeCapture.release

    def tracked_capture(index, backend=None):
        held.append(("open", DEVICE_LOCK.locked()))
        return original_capture(index, backend)

    def tracked_release(self):
        held.append(("release", DEVICE_LOCK.locked()))
        original_release(self)

    monkeypatch.setattr(fake, "VideoCapture", tracked_capture)
    monkeypatch.setattr(FakeCapture, "release", tracked_release)
    monkeypatch.setattr("scan_receipts.camera.windows_camera_names", lambda: [])

    source.open()
    source.close()
    enumerate_cameras(default_settings(), maximum=1)

    assert [kind for kind, _ in held] == ["open", "release", "open", "release"]
    assert all(locked for _, locked in held), held
    assert not DEVICE_LOCK.locked()


class TunableSource:
    is_replay = False

    def __init__(self, darker_steps: int = 10) -> None:
        self.calls: list[str] = []
        self.darker_steps = darker_steps

    def lock_controls(self) -> None:
        self.calls.append("lock")

    def boost_low_light(self) -> bool:
        self.calls.append("boost")
        return True

    def lower_exposure(self) -> bool:
        self.calls.append("darker")
        self.darker_steps -= 1
        return self.darker_steps >= 0


def reading(at: float, state: DetectorState, **values) -> DetectionMetrics:
    return DetectionMetrics(timestamp=at, state=state, **values)


def test_controls_are_locked_on_the_first_receipt_not_on_the_empty_desk() -> None:
    """A lens focused on a bare black desk is not focused on anything."""
    source = TunableSource()
    tuner = CameraTuner(source)
    for step in range(100):
        tuner.observe(reading(step * 0.1, DetectorState.READY))
    assert source.calls == []

    for step in range(3):
        tuner.observe(reading(10 + step, DetectorState.CAPTURED, paper_level=150))

    assert source.calls == ["lock"]


def test_a_washed_out_receipt_turns_the_exposure_down_in_spaced_steps() -> None:
    source = TunableSource()
    tuner = CameraTuner(source)
    for step in range(10):
        tuner.observe(
            reading(
                step * 0.125, DetectorState.SETTLING, paper_level=250, overexposed=0.6
            )
        )

    assert source.calls == ["darker"] * 4


def test_a_camera_that_cannot_go_darker_is_not_asked_forever() -> None:
    source = TunableSource(darker_steps=1)
    tuner = CameraTuner(source)
    for step in range(20):
        tuner.observe(
            reading(step * 1.0, DetectorState.SETTLING, overexposed=0.6)
        )

    assert source.calls == ["darker", "darker"]


def test_low_light_is_judged_by_the_paper_and_answered_once() -> None:
    source = TunableSource()
    tuner = CameraTuner(source)

    notices = [
        tuner.observe(reading(step, DetectorState.CAPTURED, paper_level=45))
        for step in range(4)
    ]

    assert source.calls.count("boost") == 1
    assert sum(notice is not None for notice in notices) == 1


def test_a_replayed_recording_is_never_tuned() -> None:
    source = TunableSource()
    source.is_replay = True
    CameraTuner(source).observe(
        reading(0.0, DetectorState.CAPTURED, paper_level=20, overexposed=0.9)
    )

    assert source.calls == []


def test_lowering_the_exposure_steps_down_to_the_camera_limit(monkeypatch) -> None:
    source, fake = camera_source(monkeypatch)
    monkeypatch.setattr(
        "scan_receipts.dshow_controls.control_ranges",
        lambda _name: {"exposure": ControlRange(-7, -2, 1, -5, True, -5, False)},
    )
    source.open()

    answers = [source.lower_exposure() for _ in range(3)]

    exposures = [
        value
        for prop, value in fake.opened[0].calls
        if prop == FakeCv2.CAP_PROP_EXPOSURE
    ]
    assert answers == [True, True, False]
    assert exposures == [-6.0, -7.0]
