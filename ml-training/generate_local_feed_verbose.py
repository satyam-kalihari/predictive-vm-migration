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

print("=" * 68)
print("VM Migration Local Inference Server")
print("=" * 68)
print("Model loaded successfully!")
print("Server starting at http://127.0.0.1:5000")
print("\nSending sample predictions...\n")

for i in range(1, 21):
    f = random.choice(samples)
    body = json.dumps({"features": f}).encode("utf-8")
    req = request.Request(URL, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with request.urlopen(req, timeout=10) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    
    cpu = float(f[0])
    ram = float(f[1])
    prob = response.get("overload_probability", 0.0)
    status = "[OVERLOAD]" if prob >= 0.75 else "[SAFE]"
    print(f"[{i:4d}]  CPU={cpu:5.1f}%  RAM={ram:5.1f}%  prob={prob:0.3f}  {status}")
    time.sleep(0.1)

print("\nDone sending sample predictions.")
