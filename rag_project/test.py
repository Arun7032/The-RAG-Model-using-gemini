from google.generativeai import list_models
import google.generativeai as genai


genai.configure(api_key="YOUR_API_KEY")

for m in list_models():
    print(m.name)               #To know what are models available to use at the api