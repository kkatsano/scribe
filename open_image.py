#%%
import requests
import pandas as pd
from PIL import Image
from io import BytesIO
import easyocr
import json
from dotenv import load_dotenv
import os
import pandas as pd
from rapidfuzz import fuzz
from urllib.parse import quote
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

    # print(response.output_text)
    return response.output_text


def from_image(url):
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

    Use context to reconstruct fields where possible.

    """
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": prompt
                    },
                    {
                        "type": "input_image",
                        "image_url": url
                    }
                ]
            }
        ]
    )




    # print(response.output_text)
    return response.output_text
# %%
def unpack_json(pred:pd.DataFrame, df:pd.DataFrame):

    fields = [
        "scientificName", "phylum", "class", "order", "family",
        "genus", "recordedBy", "eventDate", "locality",
        "country", "habitat", "elevation"
    ]

    records = []
    pred_urls = set(pred["jpegURL"])

    for jpeg, json_url in zip(df["jpegURL"], df["jsonURL"]):

        if jpeg not in pred_urls:
            continue

        try:
            data = requests.get(json_url, timeout=30).json()
            graph = data.get("@graph", [])

            row = {"jpegURL": jpeg}

            for field in fields:
                row[field] = None

            for item in graph:
                if not isinstance(item, dict):
                    continue

                for field in fields:
                    key = f"dwc:{field}"
                    if key in item:
                        row[field] = item[key]

            records.append(row)

        except Exception as e:
            print(f"Failed: {json_url}")
            print(e)


    json_df = pd.DataFrame(records)
    print(json_df.head())
    return json_df
# %%

def evaluate_extraction(pred, json_df):
    eval_data = pred.merge(json_df, on="jpegURL", suffixes=("_pred", "_real"))

    fields = [
        "scientificName", "phylum", "class", "order", "family",
        "genus", "recordedBy", "eventDate", "locality",
        "country", "habitat", "elevation"
    ]


    def norm(x):
        if pd.isna(x):
            return ""
        return str(x).lower().strip()


    def is_match(pred_val, gold_val, threshold=90):
        pred_val = norm(pred_val)
        gold_val = norm(gold_val)

        if pred_val == "" and gold_val == "":
            return "TN"
        if pred_val != "" and gold_val == "":
            return "FP"
        if pred_val == "" and gold_val != "":
            return "FN"

        return "TP" if fuzz.token_sort_ratio(pred_val, gold_val) >= threshold else "FP"

    rows = []

    for field in fields:
        counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        scores = []

        for _, row in eval_data.iterrows():
            result = is_match(row[f"{field}_pred"], row[f"{field}_real"])
            counts[result] += 1
            pred_val = norm(row[f"{field}_pred"])
            gold_val = norm(row[f"{field}_real"])

            score = fuzz.token_sort_ratio(pred_val, gold_val)
            scores.append(score)

        TP, FP, FN, TN = counts["TP"], counts["FP"], counts["FN"], counts["TN"]

        precision = TP / (TP + FP) if (TP + FP) else 0
        recall = TP / (TP + FN) if (TP + FN) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        accuracy = (TP + TN) / (TP + FP + FN + TN)

        rows.append({
            "field": field,
            "avg_similarity": sum(scores) / len(scores),
            "exact_match_%": sum(s == 100 for s in scores) / len(scores) * 100,
            "TP": TP,
            "FP": FP,
            "FN": FN,
            "TN": TN,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })

    eval_ = pd.DataFrame(rows)
    print(eval_)
    return eval_


# eval_df.to_csv("evaluation_metrics.csv", index=False)
#%%
def main(file_dir: str, sheet_name: str, method: str):
    df = pd.read_excel(file_dir, sheet_name)

    sample = df.sample(n=50, random_state=42)

    rows = []

    for idx, url in enumerate(sample.jpegURL):
        u = quote(str(url), safe=":/")
        print(f"Processing {idx + 1}/{len(sample)}: {u}", flush=True)

        try:
            # response = requests.get(u, timeout=10)
            # response.raise_for_status()
            if method == "ocr":
                results = reader.readtext(u)
                ocr_text = [item[1] for item in results]

                structured = structure_ocr_text(ocr_text)
            elif method =="openai":
                structured = from_image(u)
            else:
                raise ValueError("method must be either 'ocr' or 'openai'")
            structured = (
                structured
                .replace("```json", "")
                .replace("```", "")
                .strip()
            )

            structured = json.loads(structured)
            structured["jpegURL"] = u

            print(structured, flush=True)
            rows.append(structured)

            # with open("results.jsonl", "a", encoding="utf-8") as f:
            #     f.write(json.dumps(structured) + "\n")

            print("+++++++++++++++++++++++++++", flush=True)

        except Exception as e:
            print(f"Failed: {u}", flush=True)
            print(e, flush=True)
            continue

    on_labeled = pd.DataFrame(rows)
    on_labeled.to_csv(f"new_comparison_{method}.csv", index=False)
    return on_labeled



# %%
if __name__=="__main__":
    extracted=main("techtest_herbariumdata.xlsx", sheet_name="new_data", method="openai")
    df=pd.read_excel("techtest_herbariumdata.xlsx", sheet_name="new_data")
    pred=extracted.rename(columns={'scientific_name':'scientificName'})
    json_df=unpack_json(extracted, df)
    
    eval_df = evaluate_extraction(pred, json_df)

