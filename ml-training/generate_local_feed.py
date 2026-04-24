import json
import random
import time
from urllib import request

URL = "http://127.0.0.1:5000/predict"

samples = [
    [72.4, 95.1, 45.0, 6, 70.0, 65.0, 90.0, 2.4, 5.1, 69.1],
    [45.2, 41.3, 20.0, 3, 47.0, 50.0, 43.0, -1.8, -1.7, 47.4],
    [88.9, 92.0, 55.0, 7, 83.2, 78.9, 88.3, 5.7, 3.7, 83.7],
    [51.0, 49.8, 28.0, 4, 54.1, 53.0, 50.2, -3.1, -0.4, 52.7],
]

for i in range(20):
    f = random.choice(samples)
    body = json.dumps({"features": f}).encode("utf-8")
    req = request.Request(URL, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with request.urlopen(req, timeout=10) as resp:
        _ = resp.read().decode("utf-8")
    time.sleep(0.2)

print("Done sending sample predictions.")
