from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from fractions import Fraction
from pathlib import Path
from io import BytesIO

import av
import numpy as np
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, RTCConfiguration, RTCIceServer
from aiortc.mediastreams import VideoStreamTrack
from PIL import Image

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
UPLOAD_DIR = ROOT / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

pcs: set[RTCPeerConnection] = set()
uploads: dict[str, Path] = {}
logger = logging.getLogger("ltx_fifo_webrtc")


class VideoQueueTrack(VideoStreamTrack):
    def __init__(self, queue: asyncio.Queue, fps: int):
        super().__init__()
        self.queue = queue
        self.fps = fps
        self._pts = 0
        self._time_base = Fraction(1, fps)

    async def recv(self) -> av.VideoFrame:
        frame = await self.queue.get()
        if hasattr(frame, "numpy"):
            frame = frame.numpy()
        vframe = av.VideoFrame.from_ndarray(frame, format="rgb24")
        vframe.pts = self._pts
        vframe.time_base = self._time_base
        self._pts += 1
        return vframe


class SimRuntime:
    def __init__(self, width: int, height: int, fps: int, latency_ms: int = 500):
        self.width = width
        self.height = height
        self.fps = fps
        self.latency_ms = latency_ms
        self.config = argparse.Namespace(fps=fps)
        self._subscribers: set[asyncio.Queue] = set()
        self._stop = asyncio.Event()
        self._prompt = "sim"

    def subscribe(self, maxsize: int = 60) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    async def update_control(self, payload: dict) -> None:
        prompt = payload.get("prompt")
        if prompt:
            self._prompt = prompt

    def _make_frame(self) -> np.ndarray:
        # Simple deterministic color based on prompt hash.
        h = abs(hash(self._prompt)) % 255
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[..., 0] = (h + 50) % 255
        frame[..., 1] = (h + 120) % 255
        frame[..., 2] = (h + 200) % 255
        return frame

    async def run(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(self.latency_ms / 1000.0)
            frame = self._make_frame()
            for q in list(self._subscribers):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                q.put_nowait(frame)

    def stop(self) -> None:
        self._stop.set()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LTX-2 FIFO WebRTC demo")
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--gemma-root", required=True)
    parser.add_argument("--spatial-upsampler-path", default=None)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--window-frames", type=int, default=33)
    parser.add_argument("--step-frames", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp8-transformer", action="store_true", default=True)
    parser.add_argument("--no-fp8-transformer", dest="fp8_transformer", action="store_false")
    parser.add_argument("--one-stage", dest="use_two_stage", action="store_false")
    parser.add_argument("--two-stage", dest="use_two_stage", action="store_true", default=True)
    parser.add_argument("--lora", nargs=2, action="append", metavar=("PATH", "STRENGTH"))
    parser.add_argument("--simulate", action="store_true", help="Run without torch; simulate generation latency.")
    parser.add_argument("--sim-latency-ms", type=int, default=500, help="Simulated generation latency per frame.")
    parser.add_argument("--denoiser", action="store_true", help="Enable CPU denoiser (blocking).")
    parser.add_argument("--denoiser-bin", default=None, help="Path to denoiser_fast binary.")
    parser.add_argument("--denoiser-amount", type=float, default=0.95)
    parser.add_argument("--denoiser-fast", type=int, default=1)
    parser.add_argument("--denoiser-radius", type=int, default=5)
    parser.add_argument("--denoiser-tmp-dir", default=None)
    parser.add_argument(
        "--prompt-boost-frames",
        type=int,
        default=16,
        help="Re-noise last N frames when prompt changes (0 disables).",
    )
    parser.add_argument(
        "--debug-input-dump",
        default=None,
        help="Directory to dump decoded input frames (before denoise).",
    )
    parser.add_argument(
        "--debug-input-every",
        type=int,
        default=1,
        help="Dump input every N chunks when --debug-input-dump is set.",
    )
    parser.add_argument(
        "--fifo-inner-steps",
        type=int,
        default=1,
        help="Number of denoise sub-steps per FIFO chunk (>=1).",
    )
    parser.add_argument(
        "--fifo-last-frame-conditioning",
        action="store_true",
        default=True,
        help="Use last generated frame as image conditioning for next chunk in i2v modes.",
    )
    parser.add_argument(
        "--no-fifo-last-frame-conditioning",
        dest="fifo_last_frame_conditioning",
        action="store_false",
        help="Disable last-frame image conditioning in FIFO.",
    )
    parser.add_argument(
        "--fifo-image-strength-scale",
        type=float,
        default=0.5,
        help="Scale factor applied to image_strength for FIFO last-frame conditioning.",
    )
    parser.add_argument(
        "--fifo-strength-auto",
        action="store_true",
        default=True,
        help="Enable adaptive FIFO strength based on frame diffs.",
    )
    parser.add_argument(
        "--no-fifo-strength-auto",
        dest="fifo_strength_auto",
        action="store_false",
        help="Disable adaptive FIFO strength.",
    )
    parser.add_argument(
        "--fifo-strength-scale-min",
        type=float,
        default=0.2,
        help="Minimum adaptive FIFO strength scale.",
    )
    parser.add_argument(
        "--fifo-strength-scale-max",
        type=float,
        default=0.6,
        help="Maximum adaptive FIFO strength scale.",
    )
    parser.add_argument(
        "--fifo-strength-scale-step",
        type=float,
        default=0.02,
        help="Step size for adaptive FIFO strength scale.",
    )
    parser.add_argument(
        "--fifo-strength-target-diff",
        type=float,
        default=6.0,
        help="Target mean absolute diff between previous last frame and current first frame.",
    )
    parser.add_argument(
        "--fifo-strength-diff-tolerance",
        type=float,
        default=2.0,
        help="Tolerance around target diff before adjusting strength.",
    )
    parser.add_argument(
        "--fifo-strength-downsample",
        type=int,
        default=4,
        help="Downsample factor when computing frame diffs for adaptive strength.",
    )
    parser.add_argument(
        "--fifo-refresh-every",
        type=int,
        default=0,
        help="Apply micro-noise to FIFO tail every N chunks (0 disables).",
    )
    parser.add_argument(
        "--fifo-refresh-noise-scale",
        type=float,
        default=0.0,
        help="Micro-noise scale for periodic FIFO refresh.",
    )
    parser.add_argument(
        "--fifo-anchor",
        action="store_true",
        default=False,
        help="Enable persistent latent anchor frame.",
    )
    parser.add_argument(
        "--no-fifo-anchor",
        dest="fifo_anchor",
        action="store_false",
        help="Disable persistent latent anchor frame.",
    )
    parser.add_argument(
        "--fifo-anchor-strength",
        type=float,
        default=1.0,
        help="Strength for persistent latent anchor blend (0..1).",
    )
    parser.add_argument(
        "--fifo-anchor-latent-idx",
        type=int,
        default=0,
        help="Latent frame index used for persistent anchor.",
    )
    parser.add_argument(
        "--fifo-image-strength-cap",
        type=float,
        default=0.6,
        help="Maximum strength for FIFO last-frame conditioning.",
    )
    parser.add_argument(
        "--fifo-conditioning-crf",
        type=int,
        default=0,
        help="CRF for FIFO last-frame conditioning (0 disables compression).",
    )
    parser.add_argument(
        "--fifo-last-frames",
        type=int,
        default=2,
        help="Number of last frames to use for FIFO image conditioning.",
    )
    parser.add_argument(
        "--fifo-conditioning-source",
        default="latent",
        choices=("latent", "frames"),
        help="Source for FIFO conditioning: latent (no re-encode) or frames (encode last frames).",
    )
    parser.add_argument(
        "--fifo-tail-noise-scale",
        type=float,
        default=1.0,
        help="Noise scale for newly injected FIFO tail frames.",
    )
    parser.add_argument(
        "--fifo-tail-init-from-last",
        action="store_true",
        default=True,
        help="Initialize new FIFO tail frames from the last existing frame before adding noise.",
    )
    parser.add_argument(
        "--no-fifo-tail-init-from-last",
        dest="fifo_tail_init_from_last",
        action="store_false",
        help="Disable FIFO tail initialization from last frame.",
    )
    parser.add_argument(
        "--debug-fifo-cond-dump",
        default=None,
        help="Directory to dump FIFO conditioning frames.",
    )
    parser.add_argument(
        "--debug-fifo-cond-every",
        type=int,
        default=1,
        help="Dump FIFO conditioning frames every N chunks.",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ice-server", action="append", default=[], help="STUN/TURN URL. Repeatable.")
    parser.add_argument("--ice-username", default=None)
    parser.add_argument("--ice-credential", default=None)
    parser.add_argument("--ice-policy", default="all", choices=("all", "relay"), help="ICE transport policy.")
    parser.add_argument("--debug", action="store_true", help="Enable verbose server logs.")
    parser.add_argument("--log-frames-every", type=int, default=60, help="Log every N frames per stream.")
    parser.add_argument("--mjpeg-timeout", type=float, default=5.0, help="Seconds to wait for a frame before logging.")
    return parser


def normalize_loras(raw_loras: list[list[str]] | None) -> list[tuple[str, float]]:
    if not raw_loras:
        return []
    return [(path, float(strength)) for path, strength in raw_loras]


def create_app(
    runtime: LtxFifoRuntime,
    rtc_config: RTCConfiguration | None,
    ice_servers: list[dict],
    ice_policy: str,
    log_frames_every: int,
    mjpeg_timeout: float,
) -> web.Application:
    app = web.Application()
    app["rtc_config"] = rtc_config
    app["ice_servers"] = ice_servers
    app["ice_policy"] = ice_policy
    app["log_frames_every"] = log_frames_every
    app["mjpeg_timeout"] = mjpeg_timeout

    async def index(_: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC_DIR / "index.html")

    async def offer(request: web.Request) -> web.Response:
        params = await request.json()
        offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

        rtc_conf = app.get("rtc_config")
        pc = RTCPeerConnection(configuration=rtc_conf) if rtc_conf else RTCPeerConnection()
        pcs.add(pc)
        queue = runtime.subscribe()
        pc.addTrack(VideoQueueTrack(queue, runtime.config.fps))
        logger.info("WebRTC offer from %s (pcs=%d)", request.remote, len(pcs))

        @pc.on("connectionstatechange")
        async def on_connectionstatechange() -> None:
            logger.info("WebRTC state=%s", pc.connectionState)
            if pc.connectionState in ("failed", "closed", "disconnected"):
                runtime.unsubscribe(queue)
                await pc.close()
                pcs.discard(pc)

        await pc.setRemoteDescription(offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        return web.json_response({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})

    async def control(request: web.Request) -> web.Response:
        try:
            payload = await request.json()
            logger.info(
                "Control: mode=%s reset=%s img=%s vid=%s",
                payload.get("mode"),
                payload.get("reset"),
                "yes" if payload.get("image_id") else "no",
                "yes" if payload.get("video_id") else "no",
            )
            image_id = payload.pop("image_id", None)
            video_id = payload.pop("video_id", None)
            if image_id and image_id in uploads:
                payload["image_path"] = str(uploads[image_id])
            if video_id and video_id in uploads:
                payload["video_ref_path"] = str(uploads[video_id])
            await runtime.update_control(payload)
            return web.json_response({"ok": True})
        except Exception as exc:
            logger.exception("Control error")
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def upload(request: web.Request) -> web.Response:
        data = await request.post()
        if "file" not in data:
            return web.json_response({"error": "missing file"}, status=400)
        file_field = data["file"]
        kind = data.get("kind", "asset")
        suffix = Path(file_field.filename or "upload.bin").suffix
        file_id = uuid.uuid4().hex
        path = UPLOAD_DIR / f"{kind}_{file_id}{suffix}"
        with path.open("wb") as f:
            f.write(file_field.file.read())
        uploads[file_id] = path
        logger.info("Upload: kind=%s path=%s", kind, path)
        return web.json_response({"id": file_id, "path": str(path)})

    async def health(_: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def config(_: web.Request) -> web.Response:
        return web.json_response(
            {"iceServers": app.get("ice_servers", []), "iceTransportPolicy": app.get("ice_policy", "all")}
        )

    async def mjpeg(_: web.Request) -> web.StreamResponse:
        boundary = "frame"
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": f"multipart/x-mixed-replace; boundary={boundary}",
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await resp.prepare(_)

        queue = runtime.subscribe(maxsize=2)
        logger.info("MJPEG client connected from %s", _.remote)
        frame_count = 0
        last_log = time.monotonic()
        log_every = max(1, int(app.get("log_frames_every", 60)))
        timeout = float(app.get("mjpeg_timeout", 5.0))
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(queue.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    logger.warning("MJPEG: no frames for %.1fs (queue=%d)", timeout, queue.qsize())
                    continue
                if hasattr(frame, "numpy"):
                    frame = frame.numpy()
                if frame_count == 0 and logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "First frame stats: min=%d max=%d mean=%.2f",
                        int(frame.min()),
                        int(frame.max()),
                        float(frame.mean()),
                    )
                img = Image.fromarray(frame.astype(np.uint8), mode="RGB")
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=85)
                jpeg = buf.getvalue()
                await resp.write(
                    b"--" + boundary.encode() + b"\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                    + jpeg
                    + b"\r\n"
                )
                frame_count += 1
                if frame_count == 1 or frame_count % log_every == 0:
                    now = time.monotonic()
                    delta = now - last_log
                    fps = (log_every / delta) if delta > 0 else 0.0
                    logger.info("MJPEG sent frame %d (fps≈%.1f)", frame_count, fps)
                    last_log = now
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            logger.info("MJPEG client disconnected")
            pass
        finally:
            runtime.unsubscribe(queue)
        return resp

    app.router.add_get("/", index)
    app.router.add_post("/offer", offer)
    app.router.add_post("/control", control)
    app.router.add_post("/upload", upload)
    app.router.add_get("/health", health)
    app.router.add_get("/config", config)
    app.router.add_get("/mjpeg", mjpeg)
    app.router.add_static("/static", STATIC_DIR)

    async def on_startup(_: web.Application) -> None:
        app["runtime_task"] = asyncio.create_task(runtime.run())

    async def on_cleanup(_: web.Application) -> None:
        runtime.stop()
        task = app.get("runtime_task")
        if task:
            await task
        await asyncio.gather(*(pc.close() for pc in pcs), return_exceptions=True)

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger.info(
        "Starting server (simulate=%s, size=%dx%d, fps=%d, port=%d)",
        args.simulate,
        args.width,
        args.height,
        args.fps,
        args.port,
    )
    if args.ice_server:
        logger.info("ICE servers: %s (policy=%s)", args.ice_server, args.ice_policy)

    if args.simulate:
        runtime = SimRuntime(args.width, args.height, args.fps, latency_ms=args.sim_latency_ms)
    else:
        from ltx_fifo_runtime import FifoConfig, LtxFifoRuntime

        cfg = FifoConfig(
            checkpoint_path=args.checkpoint_path,
            gemma_root=args.gemma_root,
            spatial_upsampler_path=args.spatial_upsampler_path,
            width=args.width,
            height=args.height,
            fps=args.fps,
            window_frames=args.window_frames,
            step_frames=args.step_frames,
            seed=args.seed,
            fp8_transformer=args.fp8_transformer,
            use_two_stage=args.use_two_stage,
            loras=normalize_loras(args.lora),
            denoiser_enabled=args.denoiser,
            denoiser_bin=args.denoiser_bin,
            denoiser_amount=args.denoiser_amount,
            denoiser_fast=args.denoiser_fast,
            denoiser_radius=args.denoiser_radius,
            denoiser_tmp_dir=args.denoiser_tmp_dir,
            prompt_boost_frames=args.prompt_boost_frames,
            debug_input_dump_dir=args.debug_input_dump,
            debug_input_every=args.debug_input_every,
            fifo_inner_steps=args.fifo_inner_steps,
            fifo_last_frame_conditioning=args.fifo_last_frame_conditioning,
            fifo_image_strength_scale=args.fifo_image_strength_scale,
            fifo_image_strength_cap=args.fifo_image_strength_cap,
            fifo_strength_auto=args.fifo_strength_auto,
            fifo_strength_scale_min=args.fifo_strength_scale_min,
            fifo_strength_scale_max=args.fifo_strength_scale_max,
            fifo_strength_scale_step=args.fifo_strength_scale_step,
            fifo_strength_target_diff=args.fifo_strength_target_diff,
            fifo_strength_diff_tolerance=args.fifo_strength_diff_tolerance,
            fifo_strength_downsample=args.fifo_strength_downsample,
            fifo_refresh_every=args.fifo_refresh_every,
            fifo_refresh_noise_scale=args.fifo_refresh_noise_scale,
            fifo_anchor_enabled=args.fifo_anchor,
            fifo_anchor_strength=args.fifo_anchor_strength,
            fifo_anchor_latent_idx=args.fifo_anchor_latent_idx,
            fifo_conditioning_crf=args.fifo_conditioning_crf,
            fifo_last_frames=args.fifo_last_frames,
            debug_fifo_cond_dump_dir=args.debug_fifo_cond_dump,
            debug_fifo_cond_every=args.debug_fifo_cond_every,
            fifo_conditioning_source=args.fifo_conditioning_source,
            fifo_tail_noise_scale=args.fifo_tail_noise_scale,
            fifo_tail_init_from_last=args.fifo_tail_init_from_last,
        )
        runtime = LtxFifoRuntime(cfg)
    rtc_config = None
    ice_servers = []
    if args.ice_server:
        ice_servers = [
            {
                "urls": args.ice_server,
                "username": args.ice_username,
                "credential": args.ice_credential,
            }
        ]
        rtc_config = RTCConfiguration(
            iceServers=[RTCIceServer(urls=args.ice_server, username=args.ice_username, credential=args.ice_credential)]
        )
    app = create_app(runtime, rtc_config, ice_servers, args.ice_policy, args.log_frames_every, args.mjpeg_timeout)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
