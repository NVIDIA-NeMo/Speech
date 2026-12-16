# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Translate microphone speech into a selectable desktop audio output over WebRTC."""

import argparse
import asyncio
import hashlib
import json
import os
import queue
import threading
import wave
from collections import deque
from contextlib import aclosing
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen

import httpx
import numpy as np
import sounddevice as sd
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from av import AudioFifo, AudioFrame, AudioResampler

INPUT_RATE = 16_000
FRAME_SECONDS = 0.02
FRAME_SAMPLES = 320
FRAME_BYTES = FRAME_SAMPLES * 2
VAD_SAMPLES = 512
VAD_BYTES = VAD_SAMPLES * 2
PRE_ROLL_FRAMES = 8
END_SILENCE_FRAMES = 19
MAX_TURN_FRAMES = 90 * INPUT_RATE // VAD_SAMPLES
REFERENCE_SAMPLES = INPUT_RATE * 5
REFERENCE_HEADER = "X-Speaker-Reference-Id"
CALL_PATH = "/v1/realtime/calls"
DEFAULT_ENDPOINT = "http://127.0.0.1:8093"
SILERO_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/v6.2/src/silero_vad/data/silero_vad.onnx"
SILERO_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"


class SileroVad:
    """Run the stateful Silero ONNX model on 32 ms blocks at 16 kHz."""

    def __init__(self, path: Path | None, threshold: float) -> None:
        import onnxruntime as ort

        model = Path.home() / ".cache" / "speech-translation" / "silero-vad-v6.2.onnx"
        options = ort.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path if path is not None else _silero_model(model)),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)
        self.rate = np.array(INPUT_RATE, dtype=np.int64)
        self.threshold = threshold

    def probability(self, pcm: bytes) -> float:
        audio = np.frombuffer(pcm, dtype="<i2")[None, :] / np.float32(32768)
        inputs = np.concatenate((self.context, audio), axis=1)
        score, self.state = self.session.run(None, {"input": inputs, "state": self.state, "sr": self.rate})
        self.context = audio[:, -self.context.shape[1] :]
        return float(score.item())


class ReferenceVoice:
    """Keep the recording locally so a missing server cache entry can be restored."""

    def __init__(self, pcm: bytes) -> None:
        self.pcm = pcm
        data = BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, INPUT_RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        self.wav = data.getvalue()
        self.cached: tuple[str, str, str] | None = None

    async def offer(self, http, endpoint: str, name: str, sdp: str, notify):
        fields = {"sdp": (None, sdp), "speaker_name": (None, name)}
        if self.cached is not None and self.cached[:2] == (endpoint, name):
            response = await http.post(endpoint, files={**fields, "speaker_reference_id": (None, self.cached[2])})
            if response.status_code != 404 or response.json().get("detail") != {"code": "speaker_reference_not_found"}:
                return response
            self.cached = None

        response = await http.post(
            endpoint, files={**fields, "reference_audio": ("reference.wav", self.wav, "audio/wav")}
        )
        response.raise_for_status()
        reference_id = response.headers.get(REFERENCE_HEADER)
        if not reference_id:
            raise RuntimeError("The sidecar did not accept the reference voice. Update the sidecar and try again.")
        self.cached = (endpoint, name, reference_id)
        notify("reference", "Voice cached on sidecar")
        return response


class Utterance:
    def __init__(self) -> None:
        self.frames: asyncio.Queue[bytes | None] = asyncio.Queue()


class SpeechDetector:
    """Segment microphone audio at speech boundaries."""

    def __init__(self, utterances: asyncio.Queue, notify, vad: SileroVad) -> None:
        self.vad = vad
        self.utterances = utterances
        self.notify = notify
        self.pre_roll: deque[bytes] = deque(maxlen=PRE_ROLL_FRAMES)
        self.active: Utterance | None = None
        self.voiced_frames = 0
        self.silent_frames = 0
        self.turn_frames = 0

    def feed(self, pcm: bytes) -> None:
        probability = self.vad.probability(pcm)
        self.notify("mic_level", _level(np.frombuffer(pcm, dtype="<i2")))
        if self.active is None:
            self.pre_roll.append(pcm)
            self.voiced_frames = self.voiced_frames + 1 if probability >= self.vad.threshold else 0
            if self.voiced_frames < 3:
                return
            self.active = Utterance()
            for frame in self.pre_roll:
                self.active.frames.put_nowait(frame)
            self.turn_frames = len(self.pre_roll)
            self.pre_roll.clear()
            try:
                self.utterances.put_nowait(self.active)
            except asyncio.QueueFull as exc:
                raise RuntimeError(
                    "The translation queue is full. Restart translation before sending more speech."
                ) from exc
            self.notify("microphone", "Speech detected · capturing")
            return

        self.active.frames.put_nowait(pcm)
        self.turn_frames += 1
        self.silent_frames = 0 if probability >= self.vad.threshold - 0.20 else self.silent_frames + 1
        if self.silent_frames >= END_SILENCE_FRAMES or self.turn_frames >= MAX_TURN_FRAMES:
            self.active.frames.put_nowait(None)
            self.active = None
            self.voiced_frames = self.turn_frames = self.silent_frames = 0
            self.notify("microphone", "End of utterance · listening")


class MicrophoneTrack(AudioStreamTrack):
    def __init__(self, utterance: Utterance) -> None:
        super().__init__()
        self.utterance = utterance
        self.ready = asyncio.Event()
        self.sent_end = asyncio.Event()
        self.samples = 0
        self.next_frame_at = 0.0
        self.first_sent_at: float | None = None
        self.pending = bytearray()
        self.input_ended = False

    async def recv(self) -> AudioFrame:
        await self.ready.wait()
        loop = asyncio.get_running_loop()
        while len(self.pending) < FRAME_BYTES and not self.input_ended:
            block = await self.utterance.frames.get()
            if block is None:
                self.input_ended = True
            else:
                self.pending.extend(block)
        now = loop.time()
        if self.next_frame_at < now - FRAME_SECONDS:
            self.next_frame_at = now
        await asyncio.sleep(max(0, self.next_frame_at - loop.time()))
        self.next_frame_at += FRAME_SECONDS
        pcm = bytes(self.pending[:FRAME_BYTES])
        del self.pending[:FRAME_BYTES]
        if self.input_ended and not pcm:
            self.sent_end.set()
        if pcm and self.first_sent_at is None:
            self.first_sent_at = loop.time()
        pcm = pcm.ljust(FRAME_BYTES, b"\x00")
        frame = AudioFrame.from_ndarray(np.frombuffer(pcm, dtype="<i2")[None, :], format="s16", layout="mono")
        frame.sample_rate = INPUT_RATE
        frame.pts = self.samples
        frame.time_base = Fraction(1, INPUT_RATE)
        self.samples += FRAME_SAMPLES
        return frame


async def microphone_frames(device: int, notify):
    rate = round(sd.query_devices(device, "input")["default_samplerate"])
    loop = asyncio.get_running_loop()
    captured: asyncio.Queue[bytes] = asyncio.Queue(maxsize=250)

    def enqueue(pcm: bytes) -> None:
        if captured.full():
            captured.get_nowait()
            notify("microphone", "Microphone fell behind · resuming")
        captured.put_nowait(pcm)

    def callback(indata, frames, time_info, status) -> None:
        loop.call_soon_threadsafe(enqueue, bytes(indata))

    resampler = AudioResampler(format="s16", layout="mono", rate=INPUT_RATE)
    fifo = AudioFifo()
    with sd.RawInputStream(device=device, channels=1, dtype="int16", samplerate=rate, callback=callback):
        while True:
            pcm = await captured.get()
            frame = AudioFrame.from_ndarray(np.frombuffer(pcm, dtype="<i2")[None, :], format="s16", layout="mono")
            frame.sample_rate = rate
            for block in resampler.resample(frame):
                fifo.write(block)
                while fifo.samples >= VAD_SAMPLES:
                    yield fifo.read(VAD_SAMPLES).to_ndarray().tobytes()


async def record_reference(device: int, stop, notify) -> ReferenceVoice:
    pcm = bytearray()
    async with aclosing(microphone_frames(device, notify)) as frames:
        async for block in frames:
            if stop.is_set():
                break
            pcm.extend(block[: REFERENCE_SAMPLES * 2 - len(pcm)])
            notify("mic_level", _level(np.frombuffer(block, dtype="<i2")))
            notify("reference", f"Recording · {len(pcm) / (2 * INPUT_RATE):.1f} / 5.0 s")
            if len(pcm) >= REFERENCE_SAMPLES * 2:
                break
    if len(pcm) < INPUT_RATE or _level(np.frombuffer(pcm, dtype="<i2")) < 2:
        raise ValueError("Record at least half a second of audible speech.")
    return ReferenceVoice(bytes(pcm))


def preview_reference(pcm: bytes, device: int, stop, notify) -> None:
    output = sd.query_devices(device, "output")
    rate = round(output["default_samplerate"])
    resampler = AudioResampler(format="s16", layout="mono", rate=rate)
    with sd.RawOutputStream(device=device, channels=1, dtype="int16", samplerate=rate) as speaker:
        for offset in range(0, len(pcm), VAD_BYTES):
            if stop.is_set():
                return
            block = np.frombuffer(pcm[offset : offset + VAD_BYTES], dtype="<i2")
            notify("out_level", _level(block))
            frame = AudioFrame.from_ndarray(block[None, :], format="s16", layout="mono")
            frame.sample_rate = INPUT_RATE
            for samples in resampler.resample(frame):
                speaker.write(samples.to_ndarray().tobytes())
        for samples in resampler.resample(None):
            speaker.write(samples.to_ndarray().tobytes())


async def play_audio(device: int, track, frame, end_sample: asyncio.Future[int], notify) -> None:
    output = sd.query_devices(device, "output")
    rate = round(output["default_samplerate"])
    channels = min(2, output["max_output_channels"])
    resampler = AudioResampler(format="s16", layout="stereo" if channels == 2 else "mono", rate=rate)
    with sd.RawOutputStream(device=device, channels=channels, dtype="int16", samplerate=rate) as speaker:
        while True:
            for pcm in resampler.resample(frame):
                samples = pcm.to_ndarray()
                notify("out_level", _level(samples))
                await asyncio.to_thread(speaker.write, samples.tobytes())
            if end_sample.done() and frame.pts + frame.samples >= end_sample.result():
                for pcm in resampler.resample(None):
                    await asyncio.to_thread(speaker.write, pcm.to_ndarray().tobytes())
                return
            frame = await track.recv()


async def translate_utterance(
    http, endpoint: str, utterance: Utterance, voice: ReferenceVoice, name, player, notify
) -> str:
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    source = MicrophoneTrack(utterance)
    peer.addTrack(source)
    channel = peer.createDataChannel("oai-events", ordered=True)
    events: asyncio.Queue[dict] = asyncio.Queue()
    remote_audio = asyncio.get_running_loop().create_future()
    end_sample = asyncio.get_running_loop().create_future()
    channel.on("message", lambda message: events.put_nowait(json.loads(message)))

    @peer.on("track")
    def on_track(track):
        if track.kind == "audio" and not remote_audio.done():
            remote_audio.set_result(track)

    @peer.on("connectionstatechange")
    def on_connection_state():
        if peer.connectionState == "failed":
            events.put_nowait({"type": "error", "error": {"message": "WebRTC connection failed"}})

    async def send_input() -> None:
        source.ready.set()
        await source.sent_end.wait()
        channel.send(json.dumps({"type": "input_audio_buffer.commit"}))

    async def play() -> None:
        track = await remote_audio
        frame = await track.recv()
        if source.first_sent_at is not None:
            notify("latency", asyncio.get_running_loop().time() - source.first_sent_at)
        notify("service", "Playing Spanish")
        await player(track, frame, end_sample, notify)

    transcript = ""
    try:
        async with asyncio.timeout(15):
            notify("service", "Connecting to sidecar")
            await peer.setLocalDescription(await peer.createOffer())
            response = await voice.offer(http, endpoint, name, peer.localDescription.sdp, notify)
            response.raise_for_status()
            await peer.setRemoteDescription(RTCSessionDescription(sdp=response.text, type="answer"))
            event = await events.get()
            if event["type"] != "session.created":
                raise RuntimeError(event.get("error", {}).get("message", "No WebRTC session was created"))
        notify("service", "Translating · sending English")
        async with asyncio.timeout(150), asyncio.TaskGroup() as tasks:
            tasks.create_task(send_input())
            playback = tasks.create_task(play())
            playing = False
            while True:
                event = await events.get()
                kind = event["type"]
                if kind.endswith(".input_audio_transcription.delta"):
                    transcript += event["delta"]
                    notify("text", transcript)
                elif kind.endswith(".input_audio_transcription.completed"):
                    transcript = event["transcript"]
                    notify("text", transcript)
                elif kind == "speaker_reference.ready":
                    notify("reference", f"Voice in use · {event['speaker_name']}")
                elif kind == "input_audio_buffer.committed" and not playing:
                    notify("service", "Translating · utterance sent")
                elif kind == "response.audio.started":
                    playing = True
                elif kind == "response.audio.done":
                    samples = event["samples"]
                    if samples:
                        end_sample.set_result(samples + event.get("underrun_samples", 0))
                    else:
                        playback.cancel()
                    break
                elif kind == "error" or kind.endswith(".failed"):
                    raise RuntimeError(event.get("error", {}).get("message", "Speech processing failed"))
        notify("out_level", 0)
        notify("service", "Translation delivered" if transcript else "No speech was translated")
        return transcript
    finally:
        await peer.close()


async def run_translation(
    endpoint, input_device, output_device, voice, name, vad_path, threshold, stop, notify
) -> None:
    utterances: asyncio.Queue[Utterance] = asyncio.Queue(maxsize=8)
    notify("microphone", "Loading Silero VAD")
    detector = SpeechDetector(utterances, notify, await asyncio.to_thread(SileroVad, vad_path, threshold))

    async def capture() -> None:
        notify("microphone", "Listening")
        async with aclosing(microphone_frames(input_device, notify)) as frames:
            async for pcm in frames:
                detector.feed(pcm)

    async def output(track, frame, end_sample, notify) -> None:
        await play_audio(output_device, track, frame, end_sample, notify)

    async with httpx.AsyncClient(timeout=10) as http, asyncio.TaskGroup() as tasks:
        microphone = tasks.create_task(capture())

        async def translate_queued() -> None:
            while True:
                utterance = await utterances.get()
                notify("text", "")
                notify("latency", None)
                await translate_utterance(http, endpoint, utterance, voice, name, output, notify)

        translate = tasks.create_task(translate_queued())
        while not stop.is_set():
            await asyncio.sleep(0.1)
        microphone.cancel()
        translate.cancel()


def _level(samples: np.ndarray) -> float:
    rms = np.sqrt(np.mean(np.square(samples.astype(np.float32)))) / 32768
    return float(min(100, 160 * np.sqrt(rms)))


def _silero_model(path: Path) -> Path:
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SILERO_SHA256:
        return path
    with urlopen(SILERO_URL, timeout=15) as response:
        model = response.read(3_000_000)
    if hashlib.sha256(model).hexdigest() != SILERO_SHA256:
        raise ValueError("The downloaded Silero VAD model failed its checksum")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(model)
    os.replace(temp.name, path)
    return path


def desktop(endpoint: str, vad_path: Path | None, threshold: float) -> None:
    import tkinter as tk
    from tkinter import font, ttk

    root = tk.Tk()
    root.title("Speech Translation")
    root.minsize(720, 585)
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    root.configure(background="#111827")
    family = font.nametofont("TkDefaultFont").actual("family")
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=(family, 11), foreground="#edf4ff", background="#111827")
    style.configure("Card.TFrame", background="#1c293c")
    style.configure("Card.TLabel", background="#1c293c", foreground="#edf4ff")
    style.configure("Muted.TLabel", background="#1c293c", foreground="#a5bad6", font=(family, 10))
    style.configure("Section.TLabel", background="#1c293c", font=(family, 12, "bold"))
    style.configure("Title.TLabel", font=(family, 24, "bold"))
    style.configure("Latency.TLabel", background="#1c293c", foreground="#66edcd", font=(family, 15, "bold"))
    style.configure("TButton", background="#32465f", borderwidth=0, padding=(10, 7))
    style.map("TButton", background=[("active", "#405b7a")], foreground=[("disabled", "#889ab3")])
    style.configure("Primary.TButton", background="#59e3c2", foreground="#102721", font=(family, 11, "bold"))
    style.map(
        "Primary.TButton",
        background=[("disabled", "#35495e"), ("active", "#83f2d8")],
        foreground=[("disabled", "#a5bad6")],
    )
    style.configure("TEntry", fieldbackground="#f0f5ff", foreground="#192536", padding=4)
    style.configure("TCombobox", fieldbackground="#f0f5ff", foreground="#192536", padding=4, arrowcolor="#192536")
    style.map("TCombobox", fieldbackground=[("readonly", "#f0f5ff")], foreground=[("readonly", "#192536")])
    style.configure("Level.Horizontal.TProgressbar", background="#59e3c2", troughcolor="#34465d", borderwidth=0)
    style.configure("Error.TLabel", foreground="#ffc6b3")

    panel = ttk.Frame(root, padding=22)
    panel.grid(sticky="nsew")
    panel.columnconfigure(0, weight=1, uniform="cards")
    panel.columnconfigure(1, weight=1, uniform="cards")
    panel.rowconfigure(2, weight=1)
    ttk.Label(panel, text="English to Spanish", style="Title.TLabel").grid(
        row=0, columnspan=2, sticky="w", pady=(0, 15)
    )

    devices = sd.query_devices()
    inputs = {f"{index} · {d['name']}": index for index, d in enumerate(devices) if d["max_input_channels"]}
    outputs = {f"{index} · {d['name']}": index for index, d in enumerate(devices) if d["max_output_channels"]}
    default_input, default_output = sd.default.device
    selected_input = tk.StringVar(
        value=next((k for k, v in inputs.items() if v == default_input), next(iter(inputs), ""))
    )
    selected_output = tk.StringVar(value=_default_translation_output(outputs, default_output))
    selected_endpoint = tk.StringVar(value=endpoint)
    speaker_name = tk.StringVar(value="My voice")

    def card(title, row, column=0, columnspan=1, padx=0):
        section = ttk.Frame(panel, padding=14, style="Card.TFrame")
        section.grid(row=row, column=column, columnspan=columnspan, sticky="nsew", padx=padx, pady=(0, 12))
        section.columnconfigure(0, weight=1)
        ttk.Label(section, text=title, style="Section.TLabel").grid(row=0, columnspan=2, sticky="w", pady=(0, 6))
        return section

    settings = card("Audio and connection", 1, padx=(0, 6))
    microphone = ttk.Combobox(settings, state="readonly", values=list(inputs), textvariable=selected_input)
    speaker = ttk.Combobox(settings, state="readonly", values=list(outputs), textvariable=selected_output)
    server = ttk.Entry(settings, textvariable=selected_endpoint)
    for row, (title, control) in enumerate(
        (("Microphone", microphone), ("Translation output", speaker), ("Service endpoint", server)), start=1
    ):
        ttk.Label(settings, text=title, style="Muted.TLabel").grid(row=2 * row - 1, sticky="w", pady=(4, 2))
        control.grid(row=2 * row, sticky="ew")

    voices = card("Reference voice", 1, column=1, padx=(6, 0))
    ttk.Label(voices, text="Speaker name", style="Muted.TLabel").grid(row=1, columnspan=2, sticky="w", pady=(4, 2))
    name_entry = ttk.Entry(voices, textvariable=speaker_name)
    name_entry.grid(row=2, columnspan=2, sticky="ew")
    reference_message = tk.StringVar(value="Record up to five seconds of speech.")
    ttk.Label(voices, textvariable=reference_message, style="Card.TLabel", wraplength=286).grid(
        row=3, columnspan=2, sticky="w", pady=(9, 6)
    )
    actions = ttk.Frame(voices, style="Card.TFrame")
    actions.grid(row=4, columnspan=2, sticky="w")

    live = card("Live translation", 2, columnspan=2)
    live.columnconfigure(0, weight=1, uniform="live")
    live.columnconfigure(1, weight=1, uniform="live")
    labels = {
        "microphone": tk.StringVar(value="Microphone idle"),
        "service": tk.StringVar(value="Translation idle"),
        "reference": reference_message,
        "error": tk.StringVar(),
    }
    meters = {"mic_level": tk.DoubleVar(), "out_level": tk.DoubleVar()}
    for column, (key, meter, padding) in enumerate(
        (("microphone", "mic_level", (0, 12)), ("service", "out_level", 0))
    ):
        ttk.Label(live, textvariable=labels[key], style="Card.TLabel").grid(
            row=1, column=column, sticky="w", pady=(5, 3)
        )
        ttk.Progressbar(live, variable=meters[meter], style="Level.Horizontal.TProgressbar").grid(
            row=2, column=column, sticky="ew", padx=padding
        )
    latency = tk.StringVar(value="First audio  —")
    ttk.Label(live, textvariable=latency, style="Latency.TLabel").grid(row=3, sticky="w", pady=(10, 6))
    ttk.Label(live, text="Spanish transcript", style="Muted.TLabel").grid(row=4, sticky="w", pady=(0, 4))
    transcript = tk.Text(
        live,
        height=3,
        width=35,
        wrap="word",
        borderwidth=0,
        padx=8,
        pady=6,
        font=(family, 11),
        background="#111827",
        foreground="#edf4ff",
        state="disabled",
    )
    live.rowconfigure(5, weight=1)
    transcript.grid(row=5, columnspan=2, sticky="nsew")
    ttk.Label(panel, textvariable=labels["error"], style="Error.TLabel", wraplength=490).grid(
        row=3, column=1, sticky="w"
    )

    updates: queue.SimpleQueue = queue.SimpleQueue()
    voice = None
    worker = None
    mode = ""
    stop = threading.Event()
    closing = False

    def publish(key, value):
        updates.put((key, value))

    def refresh():
        idle = worker is None
        recorded = voice is not None
        microphone.configure(state="readonly" if idle else "disabled")
        speaker.configure(state="readonly" if idle else "disabled")
        for control in (server, name_entry):
            control.configure(state="normal" if idle else "disabled")
        record.configure(
            text="Stop recording" if mode == "record" else "Record",
            state="normal" if mode == "record" or (idle and selected_input.get() in inputs) else "disabled",
        )
        preview.configure(
            text="Stop preview" if mode == "preview" else "Play preview",
            state="normal" if mode == "preview" or (idle and recorded and bool(outputs)) else "disabled",
        )
        discard.configure(state="normal" if idle and recorded else "disabled")
        ready = (
            idle
            and recorded
            and 1 <= len(speaker_name.get().strip()) <= 80
            and selected_input.get() in inputs
            and selected_output.get() in outputs
        )
        translate.configure(
            text="Stop translating" if mode == "translate" else "Start translating",
            state="normal" if mode == "translate" or ready else "disabled",
        )

    def start_task(task_mode, action):
        nonlocal mode, worker
        mode = task_mode
        stop.clear()
        labels["error"].set("")

        def run():
            try:
                action()
            except Exception as exc:
                while isinstance(exc, ExceptionGroup):
                    exc = exc.exceptions[0]
                publish("error", str(exc))
            finally:
                publish("idle", task_mode)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        refresh()

    def toggle_record():
        if mode == "record":
            stop.set()
            return
        device = inputs[selected_input.get()]
        labels["microphone"].set("Recording reference")

        def record_clip():
            publish("clip", asyncio.run(record_reference(device, stop, publish)))

        start_task("record", record_clip)

    def toggle_preview():
        if mode == "preview":
            stop.set()
            return
        device = default_output if default_output in outputs.values() else outputs[selected_output.get()]
        labels["service"].set("Playing reference preview")
        start_task("preview", lambda: preview_reference(voice.pcm, device, stop, publish))

    def discard_clip():
        nonlocal voice
        voice = None
        reference_message.set("Record up to five seconds of speech.")
        refresh()

    def toggle_translation():
        if mode == "translate":
            stop.set()
            translate.configure(text="Stopping…", state="disabled")
            return
        url = selected_endpoint.get().strip().rstrip("/")
        try:
            parsed = urlsplit(url)
            valid = parsed.scheme in {"http", "https"} and parsed.hostname and not (parsed.query or parsed.fragment)
        except ValueError:
            valid = False
        if not valid:
            labels["error"].set("Enter an HTTP or HTTPS service endpoint.")
            return
        if not url.endswith(CALL_PATH):
            url += CALL_PATH
        in_device, out_device = inputs[selected_input.get()], outputs[selected_output.get()]
        name = speaker_name.get().strip()
        publish("text", "")
        publish("latency", None)
        labels["service"].set("Ready")
        start_task(
            "translate",
            lambda: asyncio.run(
                run_translation(url, in_device, out_device, voice, name, vad_path, threshold, stop, publish)
            ),
        )

    def poll():
        nonlocal mode, worker, voice
        while not updates.empty():
            key, value = updates.get_nowait()
            if key == "idle":
                worker = None
                mode = ""
                if closing:
                    root.destroy()
                    return
                labels["microphone"].set("Microphone idle")
                labels["service"].set("Translation idle")
                for meter in meters.values():
                    meter.set(0)
                if value == "record":
                    reference_message.set(
                        f"{len(voice.pcm) / (2 * INPUT_RATE):.1f} s recorded · preview or replace"
                        if voice is not None
                        else "Record up to five seconds of speech."
                    )
                refresh()
            elif key == "clip":
                voice = value
            elif key == "text":
                transcript.configure(state="normal")
                transcript.delete("1.0", "end")
                transcript.insert("1.0", value)
                transcript.configure(state="disabled")
                transcript.see("end")
            elif key == "latency":
                latency.set("First audio  —" if value is None else f"First audio  {value:.2f} s")
            elif key in meters:
                meters[key].set(value)
            else:
                labels[key].set(value)
        root.after(40, poll)

    def close():
        nonlocal closing
        if worker is None:
            root.destroy()
        else:
            closing = True
            stop.set()

    record = ttk.Button(actions, text="Record", width=0, command=toggle_record)
    preview = ttk.Button(actions, text="Play preview", width=0, command=toggle_preview)
    discard = ttk.Button(actions, text="Discard", width=0, command=discard_clip)
    for column, button in enumerate((record, preview, discard)):
        button.grid(row=0, column=column, padx=(0, 5))
    translate = ttk.Button(panel, style="Primary.TButton", text="Start translating", command=toggle_translation)
    translate.grid(row=3, sticky="w")
    speaker_name.trace_add("write", lambda *_: refresh())
    refresh()
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(40, poll)
    root.mainloop()


def _default_translation_output(outputs: dict[str, int], default_device: int) -> str:
    blackhole = [label for label in outputs if label.partition(" · ")[2].casefold().startswith("blackhole")]
    if blackhole:
        return next((label for label in blackhole if label.casefold().endswith("blackhole 2ch")), blackhole[0])
    return next((label for label, device in outputs.items() if device == default_device), next(iter(outputs), ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="Reachable HTTP base URL for the sidecar")
    parser.add_argument("--vad-model", type=Path, help="Use a local Silero v6.2 ONNX model")
    parser.add_argument(
        "--vad-threshold", type=float, default=0.65, help="Silero speech onset probability (0.25–0.99)"
    )
    args = parser.parse_args()
    if not 0.25 <= args.vad_threshold <= 0.99:
        parser.error("--vad-threshold must be between 0.25 and 0.99")
    desktop(args.endpoint, args.vad_model, args.vad_threshold)
