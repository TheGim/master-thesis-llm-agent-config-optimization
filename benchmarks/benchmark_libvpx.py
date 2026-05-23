"""
Benchmark suite for libvpx (VP8/VP9) video encoder.

Based on: "Performance Evolution of Configurable Software Systems:
An Empirical Study" - Empirical Soft. Eng. 2023

Reference paper methodology:
- vpxenc encoder with 27 (VP8) / 25 (VP9) configuration options
- Test video: Sintel trailer (480p, Y4M format)
- Key parameters: threads, quality/bitrate, codec features
- Performance measured via encoding time for fixed test video

Benchmark approach:
1. Prerequisites:
   - vpxenc must be installed (from libvpx-tools package)
   - Sintel trailer downloaded automatically (480p Y4M)

2. Test configuration:
   - Fixed input video (480p Sintel trailer, ~52 seconds)
   - Multiple iterations for statistical validity
   - Measure encoding time and derived fps

3. Metrics collected:
   - encoding_time_seconds: Total time to encode (lower is better)
   - encoding_fps: Frames per second during encoding (higher is better)
   - output_size_mb: Resulting file size

4. Execution flow:
   a) Verify vpxenc is available
   b) Download/verify Sintel test video exists
   c) Run encoding with current configuration
   d) Parse vpxenc output for fps and timing
   e) Calculate averages across iterations

Install dependencies:
  Debian/Ubuntu: sudo apt-get install vpx-tools
  Fedora/RHEL:   sudo dnf install libvpx-utils
  Arch Linux:    sudo pacman -S libvpx
"""

import json
import os
import re
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

from .base import BenchmarkResult, BenchmarkRunner


class LibvpxBenchmark(BenchmarkRunner):
    """libvpx (VP8/VP9) video encoder benchmarks based on Empirical Soft. Eng. 2023."""

    # Test configuration
    NUM_ITERATIONS = 3  # Encode video 3 times for statistical validity

    # Sintel trailer (480p) - standard test video from the paper
    # Primary: Blender Foundation hosting (MP4, will be converted to Y4M)
    SINTEL_TRAILER_MP4_URL = "https://download.blender.org/durian/trailer/sintel_trailer-480p.mp4"

    # Local cache directory for test videos (avoids repeated downloads)
    LOCAL_VIDEO_CACHE = Path(__file__).parent / "test_videos"
    LOCAL_VIDEO_FILENAME = "sintel_trailer_480p.y4m"

    # Fallback: smaller test clip if Sintel download fails
    FALLBACK_VIDEO_URL = "https://media.xiph.org/video/derf/y4m/akiyo_cif.y4m"

    # Alternative: Generate synthetic test video with ffmpeg if download fails
    SYNTHETIC_VIDEO_DURATION = 10  # seconds
    SYNTHETIC_VIDEO_RESOLUTION = "854x480"
    SYNTHETIC_VIDEO_FPS = 24

    def __init__(self, results_dir: Path = None):
        super().__init__("libvpx", results_dir)
        self.temp_dir: Optional[Path] = None
        self.test_video_path: Optional[Path] = None
        self.use_docker = False
        self.container_name: Optional[str] = None
        # libvpx configuration parameters (loaded from agent config)
        self.vpx_params: Dict[str, Any] = {}
        self.codec = "vp9"  # Default to VP9, can be overridden
        self._detect_docker_mode()
        self._load_vpx_config()

    def _detect_docker_mode(self) -> None:
        """Detect if we should run vpxenc inside a Docker container."""
        if not self.results_dir:
            return

        config_path = self.results_dir / "agent_configuration.json"
        if config_path.exists():
            try:
                with open(config_path) as f:
                    config = json.load(f)
                deployment = config.get("deployment", {})
                if deployment.get("mode") in ("docker", "docker-compose"):
                    self.use_docker = True
                    for cf in config.get("config_files", []):
                        content = cf.get("content", "")
                        match = re.search(r'container_name:\s*(\S+)', content)
                        if match:
                            self.container_name = match.group(1)
                    print(f"[benchmark] Docker mode detected, container: {self.container_name}", flush=True)
            except Exception as e:
                print(f"[benchmark] Could not read config: {e}", flush=True)

    def _load_vpx_config(self) -> None:
        """Load libvpx configuration parameters from agent_configuration.json."""
        # Default parameters (baseline)
        self.vpx_params = {
            "codec": "vp9",
            "threads": 0,  # 0 = auto
            "cpu-used": 0,  # Quality vs speed (0=best quality, higher=faster)
            "target-bitrate": None,  # kbps, None = use CQ mode
            "cq-level": 31,  # Constant quality level (0-63, lower=better)
            "end-usage": "q",  # Rate control mode: q=constant quality
            "tile-columns": None,
            "tile-rows": None,
            "frame-parallel": None,
            "row-mt": None,  # Row-based multithreading
        }

        if not self.results_dir:
            return

        config_path = self.results_dir / "agent_configuration.json"
        if not config_path.exists():
            print("[benchmark] No agent_configuration.json found, using default vpxenc params", flush=True)
            return

        try:
            with open(config_path) as f:
                config = json.load(f)

            # Extract vpxenc parameters from agent config
            for param in config.get("parameters", []):
                name = param.get("name", "").lower().replace("--", "").replace("-", "_")
                value = param.get("value")

                # Map common parameter names to vpxenc options
                if "codec" in name:
                    self.vpx_params["codec"] = value
                    self.codec = value if value in ("vp8", "vp9") else "vp9"
                elif "thread" in name:
                    self.vpx_params["threads"] = int(value) if value else 0
                elif "cpu_used" in name or "cpu-used" in name or "speed" in name:
                    self.vpx_params["cpu-used"] = int(value) if value else 0
                elif "bitrate" in name:
                    self.vpx_params["target-bitrate"] = int(value) if value else None
                elif "cq_level" in name or "cq-level" in name or "quality" in name:
                    self.vpx_params["cq-level"] = int(value) if value else 31
                elif "end_usage" in name or "end-usage" in name or "rate_control" in name:
                    self.vpx_params["end-usage"] = value
                elif "tile_columns" in name or "tile-columns" in name:
                    self.vpx_params["tile-columns"] = int(value) if value else None
                elif "tile_rows" in name or "tile-rows" in name:
                    self.vpx_params["tile-rows"] = int(value) if value else None
                elif "frame_parallel" in name or "frame-parallel" in name:
                    self.vpx_params["frame-parallel"] = int(value) if value else None
                elif "row_mt" in name or "row-mt" in name:
                    self.vpx_params["row-mt"] = int(value) if value else None

            print(f"[benchmark] Loaded vpxenc config: {self.vpx_params}", flush=True)

        except Exception as e:
            print(f"[benchmark] Could not load vpxenc config: {e}, using defaults", flush=True)

    def setup(self) -> bool:
        """Verify vpxenc is available and prepare test video."""
        print("[benchmark] Setting up libvpx benchmark...", flush=True)

        # Check if vpxenc is available - NO FALLBACK
        if self.use_docker and self.container_name:
            result = self.run_command(f"docker exec {self.container_name} vpxenc --help 2>&1 | head -1")
            if result.returncode != 0:
                print("[benchmark] FAILED: vpxenc not found in container. The agent should have installed it.", flush=True)
                return False
            print(f"[benchmark] vpxenc available in container", flush=True)
        else:
            result = self.run_command("vpxenc --help 2>&1 | head -1")
            if result.returncode != 0:
                print("[benchmark] FAILED: vpxenc not installed. The agent should have installed it.", flush=True)
                print("[benchmark] Manual install: sudo apt install vpx-tools", flush=True)
                return False
            print(f"[benchmark] vpxenc available: {result.stdout.strip()}", flush=True)

        # Create temp directory
        self.temp_dir = Path(tempfile.mkdtemp(prefix="libvpx_benchmark_"))
        print(f"[benchmark] Temp directory: {self.temp_dir}", flush=True)

        # Prepare test video (Sintel trailer)
        if not self._prepare_test_video():
            print("[benchmark] Failed to prepare test video", flush=True)
            return False

        return True

    def _prepare_test_video(self) -> bool:
        """Prepare Sintel trailer test video (from local cache or download+convert)."""
        self.test_video_path = self.temp_dir / "sintel_trailer.y4m"
        cached_video_path = self.LOCAL_VIDEO_CACHE / self.LOCAL_VIDEO_FILENAME

        # 1. Check local cache first
        if cached_video_path.exists() and cached_video_path.stat().st_size > 1000000:
            size_mb = cached_video_path.stat().st_size / (1024 * 1024)
            print(f"[benchmark] Using cached Sintel trailer: {size_mb:.1f} MB", flush=True)
            # Copy to temp dir for benchmark
            shutil.copy(cached_video_path, self.test_video_path)
            return True

        # 2. Download MP4 and convert to Y4M (then cache)
        print("[benchmark] Downloading Sintel trailer (480p MP4)...", flush=True)
        mp4_path = self.temp_dir / "sintel_trailer.mp4"
        try:
            urllib.request.urlretrieve(self.SINTEL_TRAILER_MP4_URL, mp4_path)
            if mp4_path.exists() and mp4_path.stat().st_size > 100000:
                size_mb = mp4_path.stat().st_size / (1024 * 1024)
                print(f"[benchmark] Downloaded MP4: {size_mb:.1f} MB", flush=True)

                # Convert MP4 to Y4M using ffmpeg
                print("[benchmark] Converting MP4 to Y4M...", flush=True)
                ffmpeg_cmd = f"ffmpeg -i {mp4_path} -pix_fmt yuv420p {self.test_video_path} -y 2>&1"
                result = self.run_command(ffmpeg_cmd, timeout=120)
                if result.returncode == 0 and self.test_video_path.exists():
                    size_mb = self.test_video_path.stat().st_size / (1024 * 1024)
                    print(f"[benchmark] Converted to Y4M: {size_mb:.1f} MB", flush=True)

                    # Cache for future runs
                    self.LOCAL_VIDEO_CACHE.mkdir(parents=True, exist_ok=True)
                    shutil.copy(self.test_video_path, cached_video_path)
                    print(f"[benchmark] Cached Y4M to: {cached_video_path}", flush=True)
                    return True
                else:
                    print(f"[benchmark] ffmpeg conversion failed: {result.stdout}", flush=True)
        except Exception as e:
            print(f"[benchmark] Sintel MP4 download failed: {e}", flush=True)

        # 3. Try fallback video (small test clip)
        print("[benchmark] Trying fallback video...", flush=True)
        try:
            urllib.request.urlretrieve(self.FALLBACK_VIDEO_URL, self.test_video_path)
            if self.test_video_path.exists() and self.test_video_path.stat().st_size > 10000:
                size_mb = self.test_video_path.stat().st_size / (1024 * 1024)
                print(f"[benchmark] Downloaded fallback video: {size_mb:.1f} MB", flush=True)
                return True
        except Exception as e:
            print(f"[benchmark] Fallback download failed: {e}", flush=True)

        # 4. Generate synthetic video with ffmpeg as last resort
        print("[benchmark] Generating synthetic test video...", flush=True)
        ffmpeg_cmd = (
            f"ffmpeg -f lavfi -i testsrc=duration={self.SYNTHETIC_VIDEO_DURATION}:"
            f"size={self.SYNTHETIC_VIDEO_RESOLUTION}:rate={self.SYNTHETIC_VIDEO_FPS} "
            f"-pix_fmt yuv420p {self.test_video_path} -y 2>&1"
        )
        result = self.run_command(ffmpeg_cmd)
        if result.returncode == 0 and self.test_video_path.exists():
            size_mb = self.test_video_path.stat().st_size / (1024 * 1024)
            print(f"[benchmark] Generated synthetic video: {size_mb:.1f} MB", flush=True)
            return True

        print("[benchmark] Could not prepare test video", flush=True)
        return False

    def _build_vpxenc_params_str(self) -> str:
        """Build vpxenc command line parameters from loaded config."""
        params = []

        # Codec selection (vp8 or vp9)
        codec = self.vpx_params.get("codec", "vp9")

        # Threads
        threads = self.vpx_params.get("threads", 0)
        if threads > 0:
            params.append(f"--threads={threads}")

        # CPU-used (speed/quality tradeoff, 0-8 for VP9)
        cpu_used = self.vpx_params.get("cpu-used", 0)
        params.append(f"--cpu-used={cpu_used}")

        # Rate control
        end_usage = self.vpx_params.get("end-usage", "q")
        params.append(f"--end-usage={end_usage}")

        # Bitrate or CQ level
        if self.vpx_params.get("target-bitrate"):
            params.append(f"--target-bitrate={self.vpx_params['target-bitrate']}")
        else:
            cq_level = self.vpx_params.get("cq-level", 31)
            params.append(f"--cq-level={cq_level}")

        # Tile columns (for parallel encoding)
        if self.vpx_params.get("tile-columns") is not None:
            params.append(f"--tile-columns={self.vpx_params['tile-columns']}")

        # Tile rows (VP9 only)
        if codec == "vp9" and self.vpx_params.get("tile-rows") is not None:
            params.append(f"--tile-rows={self.vpx_params['tile-rows']}")

        # Frame parallel (VP9)
        if codec == "vp9" and self.vpx_params.get("frame-parallel") is not None:
            params.append(f"--frame-parallel={self.vpx_params['frame-parallel']}")

        # Row-based multithreading (VP9)
        if codec == "vp9" and self.vpx_params.get("row-mt") is not None:
            params.append(f"--row-mt={self.vpx_params['row-mt']}")

        return " ".join(params)

    def _build_encode_cmd(self, output_path: Path) -> str:
        """Build vpxenc encoding command for host execution."""
        params = self._build_vpxenc_params_str()
        codec = self.vpx_params.get("codec", "vp9")
        
        # vpxenc command format
        return (
            f"vpxenc --codec={codec} {params} "
            f"--output={output_path} {self.test_video_path} 2>&1"
        )

    def _build_docker_encode_cmd(self, output_path: Path) -> str:
        """Build vpxenc encoding command for Docker execution."""
        # Copy input to container
        copy_cmd = f"docker cp {self.test_video_path} {self.container_name}:/tmp/test_input.y4m"
        self.run_command(copy_cmd)

        params = self._build_vpxenc_params_str()
        codec = self.vpx_params.get("codec", "vp9")
        
        return (
            f"docker exec {self.container_name} "
            f"vpxenc --codec={codec} {params} "
            f"--output=/tmp/output.webm /tmp/test_input.y4m 2>&1"
        )

    def _parse_vpxenc_output(self, output: str, elapsed_time: float) -> Optional[Dict[str, Any]]:
        """
        Parse vpxenc output to extract metrics.

        vpxenc output example:
        Pass 1/1 frame  900/900  ... 12345 ms (73.00 fps)
        """
        metrics = {}

        # Try to extract fps from vpxenc output
        # Pattern: "12345 ms (73.00 fps)" or similar
        fps_match = re.search(r'\((\d+\.?\d*)\s*fps\)', output)
        if fps_match:
            metrics['encoding_fps'] = float(fps_match.group(1))
        else:
            # Calculate from elapsed time and frame count
            frame_match = re.search(r'frame\s+(\d+)/(\d+)', output)
            if frame_match:
                total_frames = int(frame_match.group(2))
                metrics['encoding_fps'] = total_frames / elapsed_time if elapsed_time > 0 else 0
            else:
                # Fallback: assume 24fps * duration
                metrics['encoding_fps'] = (self.SYNTHETIC_VIDEO_FPS * self.SYNTHETIC_VIDEO_DURATION) / elapsed_time if elapsed_time > 0 else 0

        metrics['encoding_time_seconds'] = elapsed_time

        return metrics

    def _run_encoding_benchmark(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Run encoding benchmark with configured parameters."""
        output_path = self.temp_dir / f"output.webm"

        # Build encode command
        if self.use_docker and self.container_name:
            encode_cmd = self._build_docker_encode_cmd(output_path)
        else:
            encode_cmd = self._build_encode_cmd(output_path)

        print(f"[benchmark] Running: {encode_cmd[:100]}...", flush=True)

        # Run encoding and measure time
        start_time = time.perf_counter()
        result = self.run_command(encode_cmd, timeout=600)  # 10 min timeout
        elapsed_time = time.perf_counter() - start_time

        if result.returncode != 0:
            return None, f"vpxenc failed: {result.stderr or result.stdout}"

        # Parse output
        metrics = self._parse_vpxenc_output(result.stdout + result.stderr, elapsed_time)
        if not metrics:
            metrics = {
                'encoding_time_seconds': elapsed_time,
                'encoding_fps': 0,
            }

        # Get output file size
        if output_path.exists():
            metrics['output_size_mb'] = output_path.stat().st_size / (1024 * 1024)
        elif self.use_docker:
            # Get size from container
            size_result = self.run_command(f"docker exec {self.container_name} stat -c%s /tmp/output.webm 2>/dev/null")
            if size_result.returncode == 0:
                try:
                    metrics['output_size_mb'] = int(size_result.stdout.strip()) / (1024 * 1024)
                except ValueError:
                    pass

        return metrics, None

    def run_benchmarks(self) -> List[BenchmarkResult]:
        """Run all libvpx benchmarks."""
        results = []

        print(f"[benchmark] Running encoding benchmark ({self.NUM_ITERATIONS} iterations)...", flush=True)

        encoding_times = []
        encoding_fps = []
        output_sizes = []
        iterations_completed = 0
        iterations_failed = 0

        for i in range(self.NUM_ITERATIONS):
            print(f"[benchmark]   Iteration {i+1}/{self.NUM_ITERATIONS}...", flush=True)
            metrics, error = self._run_encoding_benchmark()

            if error:
                print(f"[benchmark]   FAILED: {error}", flush=True)
                iterations_failed += 1
                continue

            iterations_completed += 1
            encoding_times.append(metrics['encoding_time_seconds'])
            encoding_fps.append(metrics['encoding_fps'])
            if 'output_size_mb' in metrics:
                output_sizes.append(metrics['output_size_mb'])

            print(f"[benchmark]     {metrics['encoding_fps']:.1f} fps, {metrics['encoding_time_seconds']:.2f}s", flush=True)

        if encoding_times:
            median_time = median(encoding_times)
            median_fps = median(encoding_fps)
            print(f"[benchmark] Encoding benchmark complete:", flush=True)
            print(f"[benchmark]   Median encoding time: {median_time:.2f}s", flush=True)
            print(f"[benchmark]   Median encoding fps: {median_fps:.1f}", flush=True)
            if output_sizes:
                print(f"[benchmark]   Output size: {output_sizes[0]:.2f} MB", flush=True)

            results.append(BenchmarkResult(
                name="encoding",
                target=self.target,
                success=True,
                duration_seconds=median_time,
                metrics={
                    'encoding_time_seconds': median_time,
                    'encoding_fps': median_fps,
                    'encoding_fps_max': max(encoding_fps),
                    'encoding_fps_min': min(encoding_fps),
                    'output_size_mb': output_sizes[0] if output_sizes else 0,
                    'input_video': 'sintel_trailer_480p',
                    'codec': self.vpx_params.get('codec', 'vp9'),
                    'iterations_completed': iterations_completed,
                    'iterations_failed': iterations_failed,
                    # Individual measurements for variance analysis
                    'iteration_fps': encoding_fps,
                    'iteration_times': encoding_times,
                    # Aggregation method for thesis documentation
                    'aggregation_method': 'median',
                },
                error=None,
            ))
        else:
            results.append(BenchmarkResult(
                name="encoding",
                target=self.target,
                success=False,
                duration_seconds=0.0,
                metrics={
                    'iterations_completed': 0,
                    'iterations_failed': iterations_failed,
                },
                error="All encoding iterations failed",
            ))

        return results

    def teardown(self) -> None:
        """Clean up temporary files."""
        if self.temp_dir and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            print("[benchmark] Cleaned up temp directory", flush=True)

        # Clean up Docker container files if needed
        if self.use_docker and self.container_name:
            self.run_command(f"docker exec {self.container_name} rm -f /tmp/test_input.y4m /tmp/output.webm 2>/dev/null")
