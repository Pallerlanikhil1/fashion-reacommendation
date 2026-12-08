# Fashion Finder

**Search a fashion catalog with a photo.** Pick a sample garment or upload a photo to find visually similar jackets, sneakers, and bags. The app shows each match's category and cosine similarity score.

![Demo collection of jackets, sneakers, and bags](assets/catalog.jpg)

## Run locally

Use Python 3.11–3.13. Clone this repository and run these commands from its root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

In Windows PowerShell, use these commands instead.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run main.py
```

Open the local URL Streamlit prints. The bundled demo runs on CPU and needs no account or database. On first search, TorchVision downloads about 98 MB of pretrained weights. Launch the demo once before presenting if you plan to work offline.

## A 60-second walkthrough

1. Pick **Indigo Denim Jacket** from the demo collection and set the category to **Jackets**. The app excludes the selected item and ranks the other jackets.
2. Switch to **Upload a photo** and try a JPG, PNG, or WebP of one garment you own. Keep the garment centered and fill most of the frame for best results.
3. Set **All categories** and compare the results. Explain how a category filter narrows the search while the model supplies the ranking.

## How retrieval works

```mermaid
flowchart LR
    A[Catalog photos] --> B[ResNet-50 encoder]
    C[Query photo] --> B
    B --> D[Normalized 2048-dimensional embeddings]
    D --> E[Cosine similarity and category filter]
    E --> F[Ranked results]
```

- **Feature extraction.** TorchVision's ImageNet-1K V2 preprocessing feeds a pretrained ResNet-50. Replacing its classifier with an identity layer exposes the 2,048-dimensional pooled features. Inference runs with the model in evaluation mode.
- **Ranking.** The encoder L2-normalizes each vector. The dot product of normalized query and catalog vectors is cosine similarity. The app scores the catalog exactly and caches catalog embeddings across searches. Scores express visual similarity and have no probability calibration.
- **Trade-offs.** ImageNet features can respond to color, texture, silhouette, or background. Whole-image search works best with a single centered item. The small synthetic catalog demonstrates the workflow. Measuring quality would require separate query images and labeled matches, using metrics like Recall@K or nDCG. Large catalogs could use a persistent approximate nearest-neighbor index.

## Use your own catalog

Create a `catalog/` directory next to `main.py`. Put your photos in folders such as `catalog/Jackets/` and `catalog/Sneakers/`. Restart or refresh the app and select **Local catalog** in the sidebar. The first folder under `catalog/` supplies the category. The app reads JPG, JPEG, PNG, and WebP and skips unreadable catalog images. The local catalog is ignored by Git. In a local session, uploaded query photos are processed in memory.

## Verify the project

```bash
python -m unittest discover -s tests -v
```

The suite checks image loading, catalog indexing, category and query exclusion, deterministic ranking, and the encoder shape and normalization. The encoder test uses untrained weights, so it runs offline after installing dependencies.

The demo catalog images are AI-generated. Model documentation and weights are provided by [TorchVision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html).
