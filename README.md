# 🌿 Plant Doctor: AI plant health detection with generative-AI explanations

Upload a leaf photo, and the app will:
1. **Detect** the plant and its disease with a CNN (EfficientNet-B0, transfer learning) trained on the
   [New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) (38 classes, about 87k images).
2. **Explain** the result with Claude (Anthropic) in friendly language: about the plant, when and how to water it,
   its current condition, why it's struggling, and step-by-step treatment and prevention.
3. Let you **ask follow-up questions** and **download a report**.

## Architecture
```
Leaf image ──► EfficientNet-B0 CNN ──► top-3 (plant, disease, confidence)
     │                                        │
     └──────────────► Claude (vision + text) ◄┘  + owner context (indoor/outdoor, climate, watering)
                              │
                 structured JSON report (tool use)
                              │
     Streamlit UI: About · Watering & care · Condition · Treatment · Follow-up chat · Download
```
Claude also looks at the photo itself. This lets it **cross-check the CNN** and still help with house plants
(such as monstera or pothos) that are outside the dataset's 14 crops. The UI shows whether Claude agrees with the CNN.
With no trained model in `model/`, the app runs in **Claude vision mode**.

## Project layout
```
app.py                      Streamlit web app
core/classifier.py          CNN loading + inference
core/explainer.py           Claude prompt, structured report schema, follow-up chat
train_plant_model.ipynb     Kaggle training notebook (GPU)
model/                      put plant_model.pt + class_names.json here
```

## 1. Train the model (Kaggle, about 30–45 min on a GPU)
1. kaggle.com → New Notebook → File → Import Notebook → `train_plant_model.ipynb`
2. Add Input → **new-plant-diseases-dataset** (vipoooool). Accelerator → **GPU**.
3. Run All. Then download `plant_model.pt` and `class_names.json` from the Output tab and copy them into `model/`.
   (To finish faster, set `FRACTION = 0.3` or `EPOCHS = 2`.) The notebook also saves training curves, a
   confusion matrix and a per-class report for your write-up.

## 2. Run locally
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add your Anthropic key
streamlit run app.py
```
You can also paste the API key into the app's sidebar.

## 3. Deploy (free) on Streamlit Community Cloud
Push this folder, including `model/plant_model.pt` (about 16 MB), to a GitHub repo. Then go to share.streamlit.io → New app →
pick `app.py`, and under Advanced settings → Secrets add `ANTHROPIC_API_KEY = "sk-ant-..."`.

## Tips for good results
Use a close-up of a single leaf in daylight, filling most of the frame. The CNN was trained on lab-style leaf photos,
so busy backgrounds lower its confidence. Claude's cross-check covers those cases.
