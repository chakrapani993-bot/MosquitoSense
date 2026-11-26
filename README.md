# MosquitoSense

A Streamlit web application for acoustic mosquito monitoring using a Random Forest classifier.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run: `pip install -r requirements.txt`
4. Run: `streamlit run app.py`

## Train the model
Open **Train Random Forest** and upload labelled `.wav` recordings in the two separate fields:
- Mosquito audio samples
- Non-mosquito / background audio samples

At least two valid WAV files per class are required. The app trains a Random Forest model, reports held-out metrics, and saves the model under `models/`.

## Deploy to a public URL
1. Create a GitHub repository and upload this folder.
2. Open https://share.streamlit.io/ and sign in.
3. Choose **New app**, select the repository, branch, and `app.py`.
4. Deploy. Streamlit Community Cloud will provide the public app URL.

The app stores history in a local SQLite database. On hosted platforms with ephemeral storage, records may reset when the app is redeployed or its environment is rebuilt. Persistent cloud storage is needed for production use.

## Scope
This implementation follows the acoustic audio + Random Forest approach in the project's objectives. It does not claim camera-based detection or automatic IoT sensor connectivity. A real trained model requires representative labelled audio data.
