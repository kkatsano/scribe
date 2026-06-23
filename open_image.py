#%%
import requests
import pandas as pd
from PIL import Image
from io import BytesIO
import easyocr

from dotenv import load_dotenv
import os

from openai import OpenAI
load_dotenv()  # loads variables from .env

api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI()
reader = easyocr.Reader(['en'])
#%%

def open_jpeg(url_jpeg:str):
    

    response = requests.get(url_jpeg)

    img = Image.open(BytesIO(response.content))

    print(img.size)

    img.show()

# url = "https://zenodo.org/record/1483921/files/E00289691.jpg"



# %%

def structure_ocr_text(ocr_text):
# 
    prompt = f"""
    You are extracting information from a herbarium specimen label.

    Extract the following fields if present:

    - scientific_name
    - phylum
    - order
    - family
    - genus
    - class
    - recordedBy
    - eventDate
    - locality
    - country
    - habitat
    - elevation

    Rules:
    - Return NULL if a field is not present.
    - Do not invent information.
    - Preserve original spelling where possible.
    - Return valid JSON only.

    The OCR text may contain:
    - handwritten text
    - misspellings caused by OCR
    - broken line ordering

    Use context to reconstruct fields where possible.

    Label text:

    {ocr_text}
    """
    response = client.responses.create(
    model="gpt-4.1-mini",
    input=prompt
    )

    print(response.output_text)
    return response.output_text
# %%
df = pd.read_excel("techtest_herbariumdata.xlsx", sheet_name="main_data")

sample = df.sample(n=20, random_state=42)
extracted_text={}
for u in sample.jpegURL[:5]:
    # img=open_jpeg(u)
    results = reader.readtext(u)
    ocr_text=[i[1] for i in results]
    structured=structure_ocr_text(ocr_text)
    print(structured)
    extracted_text[u]=structured
    print("+++++++++++++++++++++++++++")
# %%




for r in results:
    print(r[1])