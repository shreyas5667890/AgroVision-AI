import requests

API_KEY = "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"

questions = [
    "What is artificial intelligence? Answer in 3-4 sentences.",
    "What is machine learning? Answer in 3-4 sentences.",
    "What is deep learning? Answer in 3-4 sentences.",
    "What is the difference between AI and ML? Answer in 4-5 bullet points.",
    "How does a Random Forest algorithm work? Answer in 4-5 bullet points."
]

for i, question in enumerate(questions, 1):

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "openai/gpt-5",
                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ],
                "max_tokens": 1000
            },
            timeout=60
        )

        print(f"\nQuestion {i}: {question}")

        if response.status_code == 200:
            data = response.json()

            # Safely extract answer
            choices = data.get("choices", [])

            if choices:
                message = choices[0].get("message", {})
                answer = message.get("content")

                if answer:
                    print("Answer:", answer)
                else:
                    print("Answer: No text returned")
                    print("Raw response:", data)
            else:
                print("Answer: No choices returned")
                print("Raw response:", data)

        else:
            print("API Error:", response.status_code)
            print(response.text)

    except Exception as e:
        print("Request failed:", str(e))

    print("-" * 70)