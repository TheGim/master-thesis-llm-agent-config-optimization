"""
Benchmark suite for x264 video encoder.

Based on: "Twins or False Friends? A Study on Energy Consumption and
Performance of Configurable Software" - ICSE 2023

Reference paper methodology:
- x264 H.264 video encoder with tunable configuration parameters
- Key parameters: threads, preset, tune, b-frames, cabac, ref, etc.
- Performance measured via encoding time for a fixed test video

Benchmark approach:
1. Prerequisites:
   - x264 must be installed and accessible
   - Test video (Sintel trailer or Big Buck Bunny) downloaded automatically

2. Test configuration:
   - Fixed input video (720p, ~1 minute)
   - Multiple iterations for statistical validity
   - Measure encoding time and derived fps

3. Metrics collected:
   - encoding_time_seconds: Total time to encode (lower is better)
   - encoding_fps: Frames per second during encoding (higher is better)
   - output_size_mb: Resulting file size

4. Execution flow:
   a) Verify x264 is available
   b) Download/verify test video exists
   c) Run encoding with current configuration
   d) Parse x264 output for fps and timing
   e) Calculate averages across iterations

Install dependencies:
  Debian/Ubuntu: sudo apt-get install x264 libx264-dev
  Fedora/RHEL:   sudo dnf install x264 x264-devel
  Arch Linux:    sudo pacman -S x264
  Docker:        Uses jrottenberg/ffmpeg or linuxserver/ffmpeg image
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


class X264Benchmark(BenchmarkRunner):
    """x264 video encoder benchmarks based on ICSE 2023 methodology."""

    # Test configuration
    NUM_ITERATIONS = 3  # Encode video 3 times for statistical validity

    # Test video URLs (Big Buck Bunny - open source, commonly used for testing)
    # Using 720p version for reasonable benchmark duration
    TEST_VIDEO_URLS = [
        # Primary: Blender Foundation's Big Buck Bunny (720p, ~10 seconds clip)
        "https://download.blender.org/peach/bigbuckbunny_movies/big_buck_bunny_720p_h264.mov",
        # Fallback: Xiph.org test media
        "https://media.xiph.org/video/derf/y4m/akiyo_cif.y4m",
    ]

    # Alternative: Generate synthetic test video with ffmpeg if download fails
    SYNTHETIC_VIDEO_DURATION = 10  # seconds
    SYNTHETIC_VIDEO_RESOLUTION = "1280x720"
    SYNTHETIC_VIDEO_FPS = 30

    def __init__(self, results_dir: Path = None):
        super().__init__("x264", results_dir)
        self.temp_dir: Optional[Path] = None
        self.test_video_path: Optional[Path] = None
        self.use_docker = False
        self.container_name: Optional[str] = None
        # x264 configuration parameters (loaded from agent config)
        self.x264_params: Dict[str, Any] = {}
        self._detect_docker_mode()
        self._load_x264_config()

    def _detect_docker_mode(self) -> None:
        """Detect if we should run x264 inside a Docker container."""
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
                    # Try to find container name
                    self.container_name = "x264"  # Default
                    for cf in config.get("config_files", []):
                        if "docker-compose" in cf.get("path", ""):
                            content = cf.get("content", "")
                            match = re.search(r'container_name:\s*(\S+)', content)
                            if match:
                                self.container_name = match.group(1)
                    print(f"[benchmark] Docker mode detected, container: {self.container_name}", flush=True)
            except Exception as e:
                print(f"[benchmark] Could not read config: {e}", flush=True)

    def _load_x264_config(self) -> None:
        """Load x264 configuration parameters from agent_configuration.json."""
        # Default parameters (baseline)
        self.x264_params = {
            "preset": "medium",
            "crf": 23,
            "threads": 0,  # 0 = auto
            "tune": None,
            "bframes": None,
            "ref": None,
            "cabac": True,
        }

        if not self.results_dir:
            return

        config_path = self.results_dir / "agent_configuration.json"
        if not config_path.exists():
            print("[benchmark] No agent_configuration.json found, using default x264 params", flush=True)
            return

        try:
            with open(config_path) as f:
                config = json.load(f)

            # Extract x264 parameters from agent config
            for param in config.get("parameters", []):
                name = param.get("name", "").lower()
                value = param.get("value")

                # Map common parameter names to x264 options
                if "preset" in name:
                    self.x264_params["preset"] = value
                elif "crf" in name or "quality" in name:
                    self.x264_params["crf"] = int(value) if value else 23
                elif "thread" in name or "core" in name:
                    self.x264_params["threads"] = int(value) if value else 0
                elif "tune" in name:
                    self.x264_params["tune"] = value
                elif "bframe" in name or "b-frame" in name:
                    self.x264_params["bframes"] = int(value) if value else None
                elif "ref" in name:
                    self.x264_params["ref"] = int(value) if value else None
                elif "cabac" in name:
                    self.x264_params["cabac"] = str(value).lower() in ("true", "1", "yes", "on")

            print(f"[benchmark] Loaded x264 config: {self.x264_params}", flush=True)

        except Exception as e:
            print(f"[benchmark] Could not load x264 config: {e}, using defaults", flush=True)

    def setup(self) -> bool:
        """Verify x264 is available and prepare test video."""
        print("[benchmark] Setting up x264 benchmark...", flush=True)

        # Check if x264 is available - NO FALLBACK to ffmpeg
        if self.use_docker and self.container_name:
            # Check inside container
            result = self.run_command(f"docker exec {self.container_name} x264 --version 2>&1 | head -1")
            if result.returncode != 0:
                print("[benchmark] FAILED: x264 not found in container. The agent should have installed it.", flush=True)
                return False
            print(f"[benchmark] x264 available in container: {result.stdout.strip()}", flush=True)
        else:
            # Check on host
            result = self.run_command("x264 --version 2>&1 | head -1")
            if result.returncode != 0:
                print("[benchmark] FAILED: x264 not installed. The agent should have installed it.", flush=True)
                print("[benchmark] Manual install: sudo apt install x264", flush=True)
                return False
            print(f"[benchmark] x264 available: {result.stdout.strip()}", flush=True)

        # Create temp directory
        self.temp_dir = Path(tempfile.mkdtemp(prefix="x264_benchmark_"))
        print(f"[benchmark] Temp directory: {self.temp_dir}", flush=True)

        # Prepare test video
        if not self._prepare_test_video():
            print("[benchmark] Failed to prepare test video", flush=True)
            return False

        return True

    def _prepare_test_video(self) -> bool:
        """Download or generate test video for encoding benchmark."""
        self.test_video_path = self.temp_dir / "test_input.y4m"

        # First, try to generate a synthetic test video with ffmpeg (most reliable)
        print("[benchmark] Generating synthetic test video...", flush=True)

        # Generate raw YUV4MPEG2 video (uncompressed, ideal for encoder testing)
        cmd = (
            f"ffmpeg -f lavfi -i testsrc=duration={self.SYNTHETIC_VIDEO_DURATION}:"
            f"size={self.SYNTHETIC_VIDEO_RESOLUTION}:rate={self.SYNTHETIC_VIDEO_FPS} "
            f"-f lavfi -i sine=frequency=1000:duration={self.SYNTHETIC_VIDEO_DURATION} "
            f"-pix_fmt yuv420p -y {self.test_video_path}"
        )

        result = self.run_command(cmd, timeout=120)

        if result.returncode == 0 and self.test_video_path.exists():
            size_mb = self.test_video_path.stat().st_size / (1024 * 1024)
            print(f"[benchmark] Generated test video: {size_mb:.1f} MB", flush=True)
            return True

        # Fallback: try to download a test video
        print("[benchmark] Synthetic generation failed, trying download...", flush=True)

        for url in self.TEST_VIDEO_URLS:
            try:
                print(f"[benchmark] Downloading from {url}...", flush=True)
                download_path = self.temp_dir / "downloaded_video"
                urllib.request.urlretrieve(url, download_path)

                # Convert to Y4M format for consistent testing
                cmd = f"ffmpeg -i {download_path} -pix_fmt yuv420p -y {self.test_video_path}"
                result = self.run_command(cmd, timeout=300)

                if result.returncode == 0 and self.test_video_path.exists():
                    size_mb = self.test_video_path.stat().st_size / (1024 * 1024)
                    print(f"[benchmark] Test video ready: {size_mb:.1f} MB", flush=True)
                    return True

            except Exception as e:
                print(f"[benchmark] Download failed: {e}", flush=True)
                continue

        print("[benchmark] Could not prepare test video", flush=True)
        return False

    def run_benchmarks(self) -> List[BenchmarkResult]:
        """Run x264 encoding benchmarks."""
        results = []

        # Main encoding benchmark
        encoding_result = self._run_encoding_benchmark()
        results.append(encoding_result)

        return results

    def _run_encoding_benchmark(self) -> BenchmarkResult:
        """
        Run encoding benchmark with multiple iterations.

        Measures:
        - encoding_time_seconds: Time to encode the video
        - encoding_fps: Frames encoded per second
        - output_size_mb: Size of encoded output
        """
        print(f"[benchmark] Running encoding benchmark ({self.NUM_ITERATIONS} iterations)...", flush=True)

        all_metrics = []
        errors = []

        for i in range(self.NUM_ITERATIONS):
            print(f"[benchmark]   Iteration {i+1}/{self.NUM_ITERATIONS}...", flush=True)

            output_path = self.temp_dir / f"output_{i}.264"
            metrics, error = self._run_encoding_iteration(output_path)

            if metrics:
                all_metrics.append(metrics)
                print(f"[benchmark]     {metrics['encoding_fps']:.1f} fps, "
                      f"{metrics['encoding_time_seconds']:.2f}s", flush=True)
            else:
                errors.append(f"Iteration {i+1}: {error}")
                print(f"[benchmark]     FAILED: {error}", flush=True)

            # Clean up output file
            if output_path.exists():
                output_path.unlink()

            # Brief pause between iterations
            time.sleep(1)

        if not all_metrics:
            return BenchmarkResult(
                name="x264_encoding",
                target=self.target,
                success=False,
                duration_seconds=0.0,
                error="; ".join(errors),
                metrics={}
            )

        # Aggregate metrics (using median for robustness)
        median_time = median(m['encoding_time_seconds'] for m in all_metrics)
        median_fps = median(m['encoding_fps'] for m in all_metrics)
        max_fps = max(m['encoding_fps'] for m in all_metrics)
        min_fps = min(m['encoding_fps'] for m in all_metrics)
        median_size = median(m.get('output_size_mb', 0) for m in all_metrics)

        metrics = {
            # Primary metrics
            "encoding_time_seconds": median_time,
            "encoding_fps": median_fps,
            "encoding_fps_max": max_fps,
            "encoding_fps_min": min_fps,
            # Output info
            "output_size_mb": median_size,
            # Test configuration
            "input_video_duration_seconds": self.SYNTHETIC_VIDEO_DURATION,
            "input_resolution": self.SYNTHETIC_VIDEO_RESOLUTION,
            "input_fps": self.SYNTHETIC_VIDEO_FPS,
            # Iteration info
            "iterations_completed": len(all_metrics),
            "iterations_failed": len(errors),
            "iteration_fps": [m['encoding_fps'] for m in all_metrics],
            # Aggregation method for thesis documentation
            "aggregation_method": "median",
        }

        print(f"[benchmark] Encoding benchmark complete:", flush=True)
        print(f"[benchmark]   Median encoding time: {median_time:.2f}s", flush=True)
        print(f"[benchmark]   Median encoding fps: {median_fps:.1f}", flush=True)
        print(f"[benchmark]   Output size: {median_size:.2f} MB", flush=True)

        return BenchmarkResult(
            name="x264_encoding",
            target=self.target,
            success=True,
            duration_seconds=sum(m['encoding_time_seconds'] for m in all_metrics),
            metrics=metrics,
            error="; ".join(errors) if errors else None
        )

    def _run_encoding_iteration(self, output_path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Run a single encoding iteration and parse results."""

        # Build x264 command
        # Using medium preset as baseline, measuring how configuration affects it
        if self.use_docker and self.container_name:
            # Copy input video to container or use mounted volume
            cmd = self._build_docker_encode_cmd(output_path)
        else:
            cmd = self._build_encode_cmd(output_path)

        start_time = time.perf_counter()
        result = self.run_command(cmd, timeout=600)  # 10 min timeout
        elapsed_time = time.perf_counter() - start_time

        if result.returncode != 0:
            return None, f"x264 failed: {result.stderr[:200] if result.stderr else 'unknown error'}"

        # Parse x264 output for metrics
        metrics = self._parse_x264_output(result.stderr or result.stdout, elapsed_time)

        if not metrics:
            # Fallback: calculate from elapsed time
            total_frames = self.SYNTHETIC_VIDEO_DURATION * self.SYNTHETIC_VIDEO_FPS
            metrics = {
                'encoding_time_seconds': elapsed_time,
                'encoding_fps': total_frames / elapsed_time if elapsed_time > 0 else 0,
            }

        # Get output file size
        if output_path.exists():
            metrics['output_size_mb'] = output_path.stat().st_size / (1024 * 1024)

        return metrics, None

    def _build_x264_params_str(self) -> str:
        """Build x264 command line parameters from loaded config."""
        params = []

        # Preset (encoding speed/quality tradeoff)
        preset = self.x264_params.get("preset", "medium")
        params.append(f"--preset {preset}")

        # CRF (quality level, 0-51, lower = better quality)
        crf = self.x264_params.get("crf", 23)
        params.append(f"--crf {crf}")

        # Threads
        threads = self.x264_params.get("threads", 0)
        if threads > 0:
            params.append(f"--threads {threads}")

        # Tune (optional)
        tune = self.x264_params.get("tune")
        if tune:
            params.append(f"--tune {tune}")

        # B-frames
        bframes = self.x264_params.get("bframes")
        if bframes is not None:
            params.append(f"--bframes {bframes}")

        # Reference frames
        ref = self.x264_params.get("ref")
        if ref is not None:
            params.append(f"--ref {ref}")

        # CABAC (entropy coding)
        if not self.x264_params.get("cabac", True):
            params.append("--no-cabac")

        return " ".join(params)

    def _build_ffmpeg_params_str(self) -> str:
        """Build ffmpeg libx264 parameters from loaded config."""
        params = ["-c:v libx264"]

        # Preset
        preset = self.x264_params.get("preset", "medium")
        params.append(f"-preset {preset}")

        # CRF
        crf = self.x264_params.get("crf", 23)
        params.append(f"-crf {crf}")

        # Threads
        threads = self.x264_params.get("threads", 0)
        if threads > 0:
            params.append(f"-threads {threads}")

        # Tune
        tune = self.x264_params.get("tune")
        if tune:
            params.append(f"-tune {tune}")

        # x264 specific options via -x264-params
        x264_opts = []
        bframes = self.x264_params.get("bframes")
        if bframes is not None:
            x264_opts.append(f"bframes={bframes}")
        ref = self.x264_params.get("ref")
        if ref is not None:
            x264_opts.append(f"ref={ref}")
        if not self.x264_params.get("cabac", True):
            x264_opts.append("cabac=0")

        if x264_opts:
            params.append(f'-x264-params "{":".join(x264_opts)}"')

        return " ".join(params)

    def _build_encode_cmd(self, output_path: Path) -> str:
        """Build x264 encoding command for host execution using agent config."""
        # Use native x264 - setup() already verified it's available
        params = self._build_x264_params_str()
        return f"x264 {params} --output {output_path} {self.test_video_path} 2>&1"

    def _build_docker_encode_cmd(self, output_path: Path) -> str:
        """Build x264 encoding command for Docker execution using agent config."""
        # Copy input to container
        copy_cmd = f"docker cp {self.test_video_path} {self.container_name}:/tmp/test_input.y4m"
        self.run_command(copy_cmd)

        # Use native x264 - setup() already verified it's available
        params = self._build_x264_params_str()
        return (
            f"docker exec {self.container_name} "
            f"x264 {params} "
            f"--output /tmp/output.264 /tmp/test_input.y4m 2>&1"
        )

    def _parse_x264_output(self, output: str, elapsed_time: float) -> Optional[Dict[str, Any]]:
        """
        Parse x264 output to extract metrics.

        x264 output example:
        encoded 300 frames, 45.23 fps, 1234.56 kb/s

        ffmpeg output example:
        frame=  300 fps= 45 q=23.0 Lsize=    1234kB time=00:00:10.00
        """
        metrics = {}

        # Try x264 native format
        x264_match = re.search(r'encoded\s+(\d+)\s+frames,\s+([\d.]+)\s+fps', output)
        if x264_match:
            frames = int(x264_match.group(1))
            fps = float(x264_match.group(2))
            metrics['encoding_fps'] = fps
            metrics['encoding_time_seconds'] = frames / fps if fps > 0 else elapsed_time
            metrics['total_frames'] = frames
            return metrics

        # Try ffmpeg format
        ffmpeg_match = re.search(r'frame=\s*(\d+)\s+fps=\s*([\d.]+)', output)
        if ffmpeg_match:
            frames = int(ffmpeg_match.group(1))
            fps = float(ffmpeg_match.group(2))
            if fps > 0:
                metrics['encoding_fps'] = fps
                metrics['encoding_time_seconds'] = frames / fps
            else:
                metrics['encoding_fps'] = frames / elapsed_time if elapsed_time > 0 else 0
                metrics['encoding_time_seconds'] = elapsed_time
            metrics['total_frames'] = frames
            return metrics

        # Fallback: parse time from ffmpeg
        time_match = re.search(r'time=(\d+):(\d+):(\d+\.?\d*)', output)
        if time_match:
            hours = int(time_match.group(1))
            minutes = int(time_match.group(2))
            seconds = float(time_match.group(3))
            total_seconds = hours * 3600 + minutes * 60 + seconds
            total_frames = self.SYNTHETIC_VIDEO_DURATION * self.SYNTHETIC_VIDEO_FPS
            metrics['encoding_time_seconds'] = elapsed_time
            metrics['encoding_fps'] = total_frames / elapsed_time if elapsed_time > 0 else 0
            return metrics

        return None

    def teardown(self) -> None:
        """Clean up temporary files."""
        if self.temp_dir and self.temp_dir.exists():
            try:
                shutil.rmtree(self.temp_dir)
                print("[benchmark] Cleaned up temp directory", flush=True)
            except Exception as e:
                print(f"[benchmark] Warning: Could not clean up {self.temp_dir}: {e}", flush=True)

        # Clean up container temp files if Docker mode
        if self.use_docker and self.container_name:
            self.run_command(f"docker exec {self.container_name} rm -f /tmp/test_input.y4m /tmp/output.264 2>/dev/null")


if __name__ == "__main__":
    benchmark = X264Benchmark()
    results = benchmark.execute()

    # Print summary
    for result in results:
        print(f"\n{result.name}: {'PASS' if result.success else 'FAIL'}")
        if result.success:
            print(f"  Encoding time: {result.metrics.get('encoding_time_seconds', 0):.2f}s")
            print(f"  Encoding fps: {result.metrics.get('encoding_fps', 0):.1f}")
            print(f"  Output size: {result.metrics.get('output_size_mb', 0):.2f} MB")
        else:
            print(f"  Error: {result.error}")
