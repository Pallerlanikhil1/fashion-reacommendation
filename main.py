from hashlib import sha256
from io import BytesIO
from pathlib import Path

import streamlit as st

from outfits import COLORS, FORMALITIES, WEIGHTS, Garment, rank_outfits
from recommender import ResNetEncoder, load_image
from weather import current_weather, find_cities


DEMO_PATH = Path(__file__).resolve().parent / "assets" / "wardrobe.jpg"
DEMO_DATA = (
    ("White Oxford shirt", "White", "Dressy", "Midweight", False),
    ("Blue chambray shirt", "Blue", "Smart casual", "Lightweight", True),
    ("Burgundy crew-neck tee", "Burgundy", "Casual", "Heavyweight", False),
    ("Navy tailored trousers", "Navy", "Dressy", "Heavyweight", False),
    ("Khaki chinos", "Beige", "Smart casual", "Lightweight", True),
    ("Blue denim jeans", "Blue", "Casual", "Heavyweight", False),
)


@st.cache_resource
def encoder():
    return ResNetEncoder()


@st.cache_data(ttl=600, max_entries=64, show_spinner=False)
def weather_for_city(city):
    return current_weather(city)


def weather_picker():
    st.subheader("Weather")
    if not st.checkbox("Use current weather"):
        return None
    with st.form("weather_search"):
        name = st.text_input("City", placeholder="e.g. Hyderabad", max_chars=100)
        search = st.form_submit_button("Find city")
    if search:
        st.session_state.weather_cities = []
        if len(name.strip()) < 2:
            st.warning("Enter a city name with at least two characters.")
        else:
            try:
                with st.spinner("Finding cities"):
                    st.session_state.weather_cities = find_cities(name.strip())
                if not st.session_state.weather_cities:
                    st.warning("No cities found. Try a nearby city or add the region.")
            except (OSError, ValueError, TypeError, KeyError):
                st.warning("City lookup is unavailable. Outfit rankings still use style.")
    cities = st.session_state.get("weather_cities", [])
    if not cities:
        return None
    city = st.selectbox("Matching city", cities, format_func=lambda match: match.label)
    try:
        with st.spinner("Getting current weather"):
            weather = weather_for_city(city)
    except (OSError, ValueError, TypeError, KeyError):
        st.warning("Current weather is unavailable. Outfit rankings still use style.")
        return None
    moisture = "Wet" if weather.wet else "Dry"
    st.write(f"**Feels like {weather.feels_like_c:g} °C · {moisture}**")
    st.caption(f"Local conditions time {weather.local_time} · [Open-Meteo](https://open-meteo.com/)")
    return weather


def demo_wardrobe():
    sheet = load_image(DEMO_PATH)
    width, height = sheet.size
    images, items = {}, []
    for index, attributes in enumerate(DEMO_DATA):
        row, column = divmod(index, 3)
        key = f"demo-{index}"
        images[key] = sheet.crop((column * width // 3, row * height // 2,
                                  (column + 1) * width // 3, (row + 1) * height // 2))
        items.append(Garment(key, *attributes))
    return items[:3], items[3:], images


def garment_preview(image):
    preview = image.copy()
    preview.thumbnail((500, 500))
    st.image(preview, width="stretch")


def read_group(label, group, uploads, images):
    items = []
    seen = set()
    pending = 0
    with st.expander(f"Tag your {label.lower()} ({len(uploads)})", expanded=bool(uploads)):
        if not uploads:
            st.caption(f"Add {label.lower()} above to set their colors and formality.")
        for upload in uploads:
            data = upload.getvalue()
            key = f"{group}-{sha256(data).hexdigest()}"
            if key in seen:
                st.caption(f"Skipped an identical copy of {upload.name}.")
                continue
            seen.add(key)
            if len(data) > 10 * 1024 * 1024:
                st.warning(f"{upload.name} exceeds 10 MB.")
                continue
            try:
                image = load_image(BytesIO(data))
            except (OSError, ValueError):
                st.warning(f"{upload.name} could not be opened as a supported photo.")
                continue
            name = Path(upload.name).stem.replace("_", " ").replace("-", " ")
            st.markdown(f"**{name}**")
            preview, tags = st.columns([1, 2])
            with preview:
                garment_preview(image)
            with tags:
                color = st.selectbox(f"Color for {name}", COLORS, index=None, key=f"{key}-color")
                formality = st.selectbox(f"Formality for {name}", FORMALITIES,
                                         index=None, key=f"{key}-formality")
                weight = st.selectbox(f"Fabric weight for {name}", WEIGHTS,
                                      index=1, key=f"{key}-weight")
                quick_dry = st.checkbox(f"Quick-dry fabric for {name}", key=f"{key}-quick-dry")
            if color is None or formality is None:
                pending += 1
                continue
            images[key] = image
            items.append(Garment(key, name, color, formality, weight, quick_dry))
    return items, pending


def duplicate_check(shirts, pants, images):
    groups = [group for group in (shirts, pants) if len(group) > 1]
    if not groups:
        st.info("Add at least two tagged shirts or two tagged pairs of pants to compare photos.")
        return
    candidates = []
    try:
        with st.spinner("Comparing garment photos with ResNet-50"):
            for group in groups:
                model = encoder()
                batches = [
                    model.encode([images[item.key] for item in group[start:start + 16]])
                    for start in range(0, len(group), 16)
                ]
                for batch_index, batch in enumerate(batches):
                    offset = batch_index * 16
                    for other_index in range(batch_index, len(batches)):
                        scores = (batch @ batches[other_index].T).tolist()
                        for row, values in enumerate(scores):
                            for column, score in enumerate(values):
                                first, second = offset + row, other_index * 16 + column
                                if second > first and score >= 0.90:
                                    candidates.append((score, group[first].name, group[second].name))
    except (OSError, RuntimeError) as error:
        st.error(f"Photo check unavailable. Check the model download. {error}")
        return
    if not candidates:
        st.info("No photo pairs met the 0.90 similarity threshold.")
    for score, first, second in sorted(candidates, reverse=True)[:10]:
        st.write(f"{first} and {second} · {min(score, 1):.3f} photo similarity")


def run():
    st.set_page_config(page_title="Wardrobe Match", page_icon="👕", layout="wide")
    st.title("Wardrobe Match")
    st.write("Find the best shirt-and-pants combinations in your closet.")
    with st.sidebar:
        st.header("Wardrobe")
        source = st.radio("Closet", ("Sample closet", "My closet"))
        limit = st.slider("Outfits to show", 1, 20, 5)
        weather = weather_picker()

    if source == "Sample closet":
        shirts, pants, images = demo_wardrobe()
    else:
        images = {}
        st.subheader("Add your clothes")
        st.caption("Upload one garment per photo. Choose its main color and formality to include it in the ranking.")
        left, right = st.columns(2)
        with left:
            uploads = st.file_uploader("Shirt photos", type=["jpg", "jpeg", "png", "webp"],
                                       accept_multiple_files=True)
            shirts, pending_shirts = read_group("Shirts", "shirt", uploads, images)
        with right:
            uploads = st.file_uploader("Pants photos", type=["jpg", "jpeg", "png", "webp"],
                                       accept_multiple_files=True)
            pants, pending_pants = read_group("Pants", "pants", uploads, images)
        if pending_shirts + pending_pants:
            st.info(f"{pending_shirts + pending_pants} item(s) need tags before they can be rated.")

    if not shirts or not pants:
        st.info("Add and tag at least one shirt and one pair of pants to see outfit ratings.")
        return

    st.subheader("Best outfits")
    pairs = rank_outfits(shirts, pants, weather)
    st.caption(f"{len(shirts)} shirts × {len(pants)} pants · {len(pairs)} combinations rated")
    for rank, pair in enumerate(pairs[:limit], 1):
        with st.container(border=True):
            shirt, pant, details = st.columns([1, 1, 2], vertical_alignment="center")
            with shirt:
                garment_preview(images[pair.shirt.key])
                st.caption(pair.shirt.name)
            with pant:
                garment_preview(images[pair.pants.key])
                st.caption(pair.pants.name)
            with details:
                title = "Best match" if rank == 1 else f"Rank {rank}"
                st.markdown(f"**{title} · {pair.rating:.1f}/10**")
                st.write(pair.color_reason)
                st.write(pair.style_reason)
                if pair.weather_points is None:
                    st.caption(f"Color {pair.color_points}/70 · Formality {pair.style_points}/30")
                else:
                    st.write(pair.weather_reason)
                    style_points = (pair.color_points + pair.style_points) * 0.6
                    st.caption(f"Style {style_points:g}/60 · Weather {pair.weather_points}/40")

    with st.expander("Check for similar garment photos"):
        st.caption("ResNet-50 can flag near-duplicates for review. Outfit ratings use the tags above.")
        if st.button("Compare garment photos"):
            duplicate_check(shirts, pants, images)


if __name__ == "__main__":
    run()
