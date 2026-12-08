from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import torch

from recommender import ResNetEncoder, build_index, demo_catalog, recommend, scan_catalog


class RecommenderTests(unittest.TestCase):
    def test_demo_tiles_decode(self):
        catalog = demo_catalog(Path(__file__).resolve().parents[1] / "assets" / "catalog.jpg")
        self.assertEqual(len(catalog), 9)
        self.assertEqual(len({item.key for item in catalog}), 9)
        self.assertTrue(all(item.image().mode == "RGB" for item in catalog))

    def test_index_skips_unreadable_images(self):
        class FakeEncoder:
            def encode(self, images):
                return torch.ones(len(images), 2)

        with TemporaryDirectory() as directory:
            folder = Path(directory) / "Jackets"
            folder.mkdir()
            (folder / "broken.jpg").write_bytes(b"broken image")
            Image.new("RGB", (16, 16)).save(folder / "denim.png")
            items, vectors, skipped = build_index(scan_catalog(folder.parent), FakeEncoder())
            self.assertEqual([item.key for item in items], ["Jackets/denim.png"])
            self.assertEqual(tuple(vectors.shape), (1, 2))
            self.assertEqual(skipped, 1)

    def test_rank_filters_and_stable_ties(self):
        items = demo_catalog(Path(__file__).resolve().parents[1] / "assets" / "catalog.jpg")
        items = [items[2], items[1], items[0], items[3]]
        vectors = torch.tensor([[0.8, 0.6], [0.8, 0.6], [1.0, 0.0], [1.0, 0.0]])
        result = recommend(items, vectors, torch.tensor([1.0, 0.0]),
                           limit=2, category="Jackets", exclude="demo-0")
        self.assertEqual([item.key for item, _ in result], ["demo-1", "demo-2"])

    def test_resnet_output_is_normalized(self):
        model = ResNetEncoder(weights=None)
        vector = model.encode([Image.new("RGB", (96, 128), "#557588")])
        self.assertEqual(tuple(vector.shape), (1, 2048))
        torch.testing.assert_close(vector.norm(dim=1), torch.ones(1))


if __name__ == "__main__":
    unittest.main()
