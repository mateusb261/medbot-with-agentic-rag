import ollama

print("ANTES")

client = ollama.Client(
    host="http://localhost:11434"
)

resp = client.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "user",
            "content": "oi"
        }
    ]
)

print("DEPOIS")
print(resp)