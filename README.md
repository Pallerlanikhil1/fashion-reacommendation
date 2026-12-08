# Wardrobe Match

**Find the best shirt-and-pants outfit from clothes you already own.** Add your wardrobe photos and rate every possible pairing on a 10-point scale, with a breakdown of color coordination and formality.

![Sample wardrobe with three shirts and three pairs of pants](assets/wardrobe.jpg)

## Run the demo

Use Python 3.11–3.13. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

On Windows PowerShell:

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run main.py
```

Open the local URL printed by Streamlit. **Sample closet** starts with three shirts and three pairs of pants, so the app ranks nine possible outfits. The sample photos are AI-generated.

## Use your own closet

1. Choose **My closet**, open the **Wardrobe** tab, and upload shirt and pants photos into their respective sections.
2. Select the main color and formality of each garment. Each fully tagged garment participates in every applicable combination.
3. Open **Outfit planner** for the highest-rated pair and its scoring breakdown. Use **Occasion** to show outfits where both pieces match the selected formality, or **Build around** to keep one garment in every result. **Outfits to show** controls how many pairs appear.
4. Choose **Save outfit** to keep a pairing in **Saved outfits** for the current session. Saved ratings reflect the current weather setting and garment tags.

The app accepts JPG, PNG, and WebP up to 10 MB and 25 megapixels per photo. Uploads and their tags are kept in the current Streamlit session. Use one garment per photo.

## Dress for current weather

Enable **Use current weather**, search for a city, and choose the correct result. The app reads current feels-like temperature and precipitation from [Open-Meteo](https://open-meteo.com/en/docs). Garment tags for **fabric weight** and **quick-dry fabric** let the app re-rank the closet. Weather accounts for 40% of the rating when available, with color and formality making up the remaining 60%.

The scoring rules favor lightweight garments at 26 °C or above, heavyweight garments at 12 °C or below, and midweight garments in between. Wet weather also favors quick-dry fabrics. These thresholds are project defaults. If the provider is unavailable, the app continues with style scores. The weather service receives the city lookup and its coordinates.

## Scoring and ResNet-50

| Component | Points | What it measures |
| --- | ---: | --- |
| Color coordination | 70 | A neutral with an accent, two different neutrals, related hues, opposing hues, or a tonal pairing |
| Formality | 30 | How closely the garments' casual, smart casual, or dressy tags match |

The app divides the total by ten and sorts every shirt-and-pants combination by its score. Equal scores use stable garment keys. A rating reflects this project's style rules and the supplied tags. It is subjective and has no calibration against stylist judgments.

**Check for similar garment photos** uses pretrained [TorchVision ResNet-50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html). It compares normalized 2,048-dimensional image embeddings within the same garment type and flags high cosine scores for review. The first optional photo check downloads the model weights. Ratings are available without that download.

## Interview walkthrough

Open **Sample closet** and show how the app considers all nine pairs. The blue chambray and khaki chinos rank first because their smart-casual formality matches and the neutral khaki balances the blue. Then switch to **My closet**, add a few photos, and show how changing a garment's tags re-ranks its combinations. Explain that the scoring rules make each suggestion inspectable and ResNet supports checking the photo collection.

## Run tests

```bash
python -m unittest discover -s tests -v
```

The tests cover complete pair generation, ranking and ties, score breakdown, empty wardrobes, photo decoding, and the ResNet output shape and normalization. The encoder test runs with untrained weights.
