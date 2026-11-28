import os
from groq import Groq

client = Groq(
    api_key=os.environ["GROQ_API_KEY"]
)

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "system",
            "content": "You are a precise programming assistant."
        },
        {
            "role": "user",
            "content": "Explain episodic memory in AI agents in three sentences."
        }
    ],
    max_completion_tokens=500
)

print(response.choices[0].message.content)

print("\nToken usage:")
print(response.usage)
