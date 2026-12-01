import speech_recognition as sr
import pyttsx3
from openai import OpenAI
import os
from dotenv import load_dotenv

# This is a simple learning example using speech recognition, a chat model, and
# local pyttsx3 playback. More capable options include speech-to-speech streaming
# (for example, OpenAI Realtime API) for faster, more natural turn-taking, or a
# pipeline with streaming STT (for example, Deepgram) and neural TTS (for
# example, ElevenLabs or Cartesia) for more expressive voices. Hosted services
# may offer free tiers, but regular use is often usage-billed; this example
# keeps the setup simple.

load_dotenv()
groqKey = os.getenv("GROQ_API_KEY")
if not groqKey:
    raise RuntimeError("API key not found...")

client = OpenAI(
    api_key=groqKey,
    base_url="https://api.groq.com/openai/v1"
)

def main():
    r = sr.Recognizer() # Speech to text

    with sr.Microphone() as source: # mic access
        r.adjust_for_ambient_noise(source=source)
        r.pause_threshold = 2
        print("Speak something...")
        audio = r.listen(source=source)

        print("Processing Audio...(STT)")
        stt = r.recognize_google(audio)

        print(f"You said: {stt}")

        SYSTEM_PROMPT = f"""
        You're an expert voice agent. You are given the transcript of what user has said using voice. You need to output as if you are voice agent and whatever you speak will be converted to audio using AI and played back to user.
        """

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": stt}
            ]
        )

        ai_response = response.choices[0].message.content
        if ai_response is None:
            raise RuntimeError("The AI model returned no response text.")

        print(f"AI Response: {ai_response}")

        tts_engine = pyttsx3.init()
        tts_engine.say(ai_response)
        tts_engine.runAndWait()

main()