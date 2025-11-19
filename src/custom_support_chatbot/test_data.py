from google import genai
genai.configure(api_key=google_api_key)
models = genai.list_models()
print([m.name for m in models])
