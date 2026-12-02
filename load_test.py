"""Sign in, then send several questions to the running API at the same time.

Start the server first (uvicorn app.main:app --host 127.0.0.1 --port 8000), then run:
    python load_test.py
    python load_test.py --requests 8 --concurrency 4
"""
import argparse
import getpass
import http.cookiejar
import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

QUESTIONS = [
    "How many days of paid annual leave does a full-time employee get?",
    "What is the minimum password length?",
    "How much does the PulseBoard Team plan cost per month?",
]

# Talk to this computer directly, never through a proxy, and keep the session cookie.
OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
)


def post(url: str, payload: dict, csrf_token: str = "") -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    if csrf_token:
        headers["X-CSRF-Token"] = csrf_token
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    try:
        with OPENER.open(request, timeout=600) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode("utf-8"))
        except ValueError:
            return exc.code, {}
    except urllib.error.URLError as exc:
        raise SystemExit(f"Could not reach {url}. Is the server running? ({exc.reason})")


def ask(base: str, question: str, csrf_token: str) -> dict:
    started = time.perf_counter()
    status, data = post(f"{base}/query", {"question": question}, csrf_token)
    return {"status": status, "cached": bool(data.get("cached")), "seconds": time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent load test for the /query endpoint.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="address of the running app")
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=3)
    args = parser.parse_args()
    base = args.url.rstrip("/")

    status, data = post(f"{base}/auth/login", {"password": getpass.getpass("App password: ")})
    if status != 200:
        raise SystemExit(f"Sign-in failed: {data.get('detail', status)}")
    csrf_token = data["csrf_token"]

    questions = [QUESTIONS[i % len(QUESTIONS)] for i in range(args.requests)]
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda question: ask(base, question, csrf_token), questions))
    wall_time = time.perf_counter() - started
    post(f"{base}/auth/logout", {}, csrf_token)

    succeeded = [r for r in results if r["status"] == 200]
    times = sorted(r["seconds"] for r in succeeded)
    print(f"Requests sent:      {len(results)} ({args.concurrency} at a time)")
    print(f"Succeeded:          {len(succeeded)}")
    print(f"Served from cache:  {sum(r['cached'] for r in succeeded)}")
    print(f"Failed:             {[r['status'] for r in results if r['status'] != 200]}")
    if times:
        print(f"Fastest / median / slowest: {times[0]:.2f}s / {statistics.median(times):.2f}s / {times[-1]:.2f}s")
    print(f"Total wall time:    {wall_time:.2f}s")
    print(f"Throughput:         {len(succeeded) / wall_time:.2f} requests per second")


if __name__ == "__main__":
    main()
