import requests
import os

API_KEY = os.environ["GEMINI_API_KEY"]

url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={API_KEY}"

payload = {
    "contents": [
        {
            "parts": [
                {
                    "text": "Reply with only the word OK"
                }
            ]
        }
    ]
}

r = requests.post(url, json=payload)

print(r.status_code)
print(r.text)