


import requests

BASE_URL = "https://velona.in/gateway/v1"
API_KEY = ""

response = requests.post(
    f"{BASE_URL.rstrip('/')}/chat/completions",
    headers={"Authorization": f"Bearer {API_KEY}"},
    json={
        "model": "tencent/hy4.1-flash",
        "messages": [{"role": "user", "content": "Say hello"}],
    },
    timeout=60,
)
print(response.status_code)
print(response.text[:1000])