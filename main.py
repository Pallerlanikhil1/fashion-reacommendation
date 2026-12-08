from pathlib import Path

import streamlit as st

from recommender import ResNetEncoder, build_index, demo_catalog, load_image, recommend, scan_catalog


ROOT = Path(__file__).resolve().parent
DEMO_IMAGE = ROOT / "assets" / "catalog.jpg"
CUSTOM_CATALOG = ROOT / "catalog"


@st.cache_resource
def encoder():
    return ResNetEncoder()


@st.cache_data(show_spinner=False, max_entries=4)
def catalog_index(source, signature):
    items = demo_catalog(DEMO_IMAGE) if source == "Demo collection" else scan_catalog(CUSTOM_CATALOG)
    return build_index(items, encoder())


def display_image(image):
    preview = image.copy()
    preview.thumbnail((720, 720))
    st.image(preview, width="stretch")


def run():
    st.set_page_config(page_title="Fashion Finder", page_icon="👕", layout="wide")
    st.title("Fashion Finder")
    st.markdown("Find visually similar clothing, shoes, and bags from a photo.")

    with st.sidebar:
        st.header("Search settings")
        sources = ["Demo collection"]
        if CUSTOM_CATALOG.is_dir():
            sources.append("Local catalog")
        source = st.selectbox("Catalog", sources)
        count = st.slider("Number of matches", 1, 9, 5)
        st.caption("ResNet-50 · Cosine similarity")

    try:
        if source == "Demo collection":
            items = demo_catalog(DEMO_IMAGE)
            signature = DEMO_IMAGE.stat().st_mtime_ns
        else:
            items = scan_catalog(CUSTOM_CATALOG)
            signature = tuple((item.key, item.path.stat().st_mtime_ns) for item in items)
    except OSError as error:
        st.error(f"Could not read the catalog. {error}")
        return

    if not items:
        st.warning("Add JPG, PNG, or WebP files under the local catalog folder.")
        return

    query_column, matches_column = st.columns([1, 2], gap="large")
    with query_column:
        st.subheader("Query image")
        mode = st.radio("Image source", ["Catalog example", "Upload a photo"], horizontal=True)
        selected = None
        query = None
        try:
            if mode == "Catalog example":
                selected = st.selectbox(
                    "Example", items, format_func=lambda item: f"{item.name} · {item.category}"
                )
                query = selected.image()
            else:
                upload = st.file_uploader("Upload a garment photo", type=["jpg", "jpeg", "png", "webp"])
                if upload is not None:
                    if upload.size > 10 * 1024 * 1024:
                        st.error("Choose a photo smaller than 10 MB.")
                    else:
                        query = load_image(upload)
        except (OSError, ValueError) as error:
            st.error(f"Could not open the query image. {error}")

        if query is not None:
            display_image(query)

    with matches_column:
        st.subheader("Closest matches")
        category = st.selectbox("Category", ["All categories", *sorted({item.category for item in items})])
        if query is None:
            st.info("Choose a catalog example or upload a photo to see matches.")
            return
        try:
            with st.spinner("Finding similar items. First use may download the model weights."):
                indexed, embeddings, skipped = catalog_index(source, signature)
                scores = recommend(
                    indexed, embeddings, encoder().encode([query])[0],
                    limit=count, category=None if category == "All categories" else category,
                    exclude=selected.key if selected else None,
                )
        except (OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not run image search. Check the catalog and model download. {error}")
            return

        if skipped:
            st.warning(f"Skipped {skipped} unreadable catalog image(s).")
        if not scores:
            st.info("There are no other items in this category.")
            return

        st.caption("Higher cosine scores indicate closer visual similarity.")
        columns = st.columns(3)
        for rank, (item, score) in enumerate(scores):
            with columns[rank % len(columns)]:
                try:
                    display_image(item.image())
                except (OSError, ValueError):
                    st.warning("Image unavailable. Refresh the catalog to update the matches.")
                st.write(item.name)
                st.caption(f"{item.category} · {score:.3f} cosine similarity")


if __name__ == "__main__":
    run()
