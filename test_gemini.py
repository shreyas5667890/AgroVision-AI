
from google import genai
import getpass

# Enter your API key securely
api_key = getpass.getpass("AQ.Ab8RN6JAKGnsMOVzre43jJXgTL4VxwFs7tYaGvZQvLO9uLq0RQ").strip()

# Initialize the Gemini client
client = genai.Client(api_key=api_key)

print("Gemini client initialized successfully!")

# Send a test prompt
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain AI in one sentence."
)

print("Gemini response:")
print(response.text)
