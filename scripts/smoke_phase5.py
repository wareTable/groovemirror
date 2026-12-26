"""Exercise a running local prototype with a generated, non-musical PCM test WAV."""
from __future__ import annotations

import argparse
import io
import time
import wave

import httpx
import numpy as np


def synthetic_wav() -> bytes:
    rate = 22050
    noise = np.random.default_rng(57)
    samples = np.zeros(rate * 2, dtype=np.float64)
    for start in (4000, 12400, 19800, 25800, 34400):
        samples[start:start + 256] = noise.normal(0, 0.25, 256) * np.exp(-np.arange(256) / 80)
    with io.BytesIO() as stream:
        with wave.open(stream, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        return stream.getvalue()


def verify(port: int, timeout: float, *, via_vite: bool = False) -> None:
    origin = f"http://127.0.0.1:{port}"
    prefix = "/api" if via_vite else ""
    with httpx.Client(base_url=origin, timeout=5, trust_env=False) as client:
        health = client.get(f"{prefix}/health")
        health.raise_for_status()
        patterns = client.get(f"{prefix}/patterns")
        patterns.raise_for_status()
        pattern = next(row for row in patterns.json()["patterns"]
                       if row["pattern_id"] == "synthetic-rock-120")
        form = {"pattern_id": pattern["pattern_id"]}
        url = f"{prefix}/analyses"
        invalid_wav = {"audio": ("invalid.wav", b"not a WAV", "audio/wav")}
        if via_vite:
            refused = client.post(url, headers={"Origin": "https://example.invalid"},
                                  data=form, files=invalid_wav)
            assert refused.status_code == 403 and refused.json()["detail"]["code"] == "invalid_origin"
        headers = {"Origin": origin} if via_vite else {}
        invalid = client.post(url, headers=headers, data=form, files=invalid_wav)
        assert invalid.status_code == 422, invalid.status_code
        started = time.monotonic()
        created = client.post(url, headers=headers, data=form,
                              files={"audio": ("synthetic-test.wav", synthetic_wav(), "audio/wav")})
        assert created.status_code == 202, created.status_code
        post_elapsed = time.monotonic() - started
        payload = created.json()
        assert set(payload) == {"analysis_id", "status", "created_at"}
        states = [payload["status"]]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            response = client.get(f'{url}/{payload["analysis_id"]}')
            response.raise_for_status()
            job = response.json()
            state = job["status"]
            if states[-1] != state:
                states.append(state)
            if state == "failed":
                raise RuntimeError(f'Analysis failed: {job["error"]["code"]}')
            if state == "succeeded":
                assert job["pattern"] == pattern
                assert job["predictions"]["schema_version"] == 1
                assert job["report"]["schema_version"] == 1 and job["report"]["timeline"]
                assert job["predictions"]["model_version"] == job["lineage"]["model_version"]
                assert job["predictions"]["preprocessing_version"] == job["lineage"]["preprocessing_version"]
                assert len(job["lineage"]["artifact_sha256"]) == 64
                print(f'Invalid WAV: HTTP {invalid.status_code}; upload: {post_elapsed:.3f} s; '
                      f'analysis: {" -> ".join(states)}; real report: {len(job["report"]["timeline"])} rows')
                if via_vite:
                    print("Vite proxy: same-origin upload accepted; other Origin returned HTTP 403.")
                return
            assert job["predictions"] is None and job["report"] is None
            time.sleep(0.2)
    raise TimeoutError("Analysis did not reach a terminal state")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="Override port 8000 (direct) or 5173 (Vite)")
    parser.add_argument("--via-vite", action="store_true", help="Use /api through the live Vite proxy")
    parser.add_argument("--timeout", type=float, default=60)
    options = parser.parse_args()
    verify(options.port or (5173 if options.via_vite else 8000), options.timeout, via_vite=options.via_vite)
