# scribe
## Install dependencies:

```bash
pip install pandas requests pillow easyocr python-dotenv rapidfuzz openai openpyxl

create .env file with:
OPENAI_API_KEY=your_openai_api_key_here

## Input Data

The script expects an Excel file named:
techtest_herbariumdata.xlsx

with sheets such as:
main_data
new_data

The input file should contain at least:
jpegURL
jsonURL

**Run Extraction**

Run the script:
python open_image.py

By default, the script samples 50 records from new_data and runs the OpenAI Vision method. Available methods are openai and ocr
To change the method, edit the bottom of the script:

extracted = main(
    "techtest_herbariumdata.xlsx",
    sheet_name="new_data",
    method="openai"
)


## Outputs

The extraction output is saved as:

new_comparison_openai.csv

or:

new_comparison_ocr.csv

depending on the selected method.

Evaluation results are saved as:

evaluation_metrics_openai.csv
Evaluation

The code compares extracted fields against metadata from jsonURL.
Metrics include:
Average fuzzy similarity
Exact match percentage
Accuracy
Precision
Recall
F1 score

Fuzzy matching uses RapidFuzz token similarity with a threshold of 90.
