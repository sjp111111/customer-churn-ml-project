
import time
import numpy as np
import requests

API_URL = "http://127.0.0.1:8000"

def benchmark(payload, requests_count=200):

    for _ in range(20):
        requests.post(API_URL + "/predict", json=payload)

    latencies = []
    start = time.perf_counter()

    for _ in range(requests_count):
        request_start = time.perf_counter()

        response = requests.post(
            API_URL + "/predict",
            json=payload
        )

        assert response.status_code == 200

        latencies.append(
            (time.perf_counter() - request_start) * 1000
        )

    elapsed = time.perf_counter() - start

    return {
        "requests": requests_count,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "throughput_rps": requests_count / elapsed
    }
