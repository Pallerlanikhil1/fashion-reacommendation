from io import BytesIO
import unittest

from PIL import Image
import torch

from outfits import Garment, rank_outfits, rate
from recommender import ResNetEncoder, load_image


class WardrobeTests(unittest.TestCase):
    def setUp(self):
        self.chambray = Garment("chambray", "Chambray shirt", "Blue", "Smart casual")
        self.oxford = Garment("oxford", "White Oxford", "White", "Dressy")
        self.chinos = Garment("chinos", "Khaki chinos", "Beige", "Smart casual")
        self.jeans = Garment("jeans", "Blue jeans", "Blue", "Casual")

    def test_ranks_every_shirt_with_every_pair_of_pants(self):
        result = rank_outfits([self.oxford, self.chambray], [self.jeans, self.chinos])
        self.assertEqual(len(result), 4)
        self.assertEqual((result[0].shirt, result[0].pants), (self.chambray, self.chinos))
        self.assertEqual(result[0].rating, 10.0)
        self.assertEqual({(pair.shirt.key, pair.pants.key) for pair in result},
                         {("oxford", "jeans"), ("oxford", "chinos"),
                          ("chambray", "jeans"), ("chambray", "chinos")})

    def test_score_breakdown_and_empty_wardrobe(self):
        pair = rate(self.oxford, self.jeans)
        self.assertEqual((pair.color_points, pair.style_points, pair.rating), (70, 8, 7.8))
        self.assertEqual(rank_outfits([self.chambray], []), [])

    def test_equal_ratings_use_stable_garment_keys(self):
        second = Garment("a-shirt", "Other chambray", "Blue", "Smart casual")
        result = rank_outfits([self.chambray, second], [self.chinos])
        self.assertEqual([pair.shirt.key for pair in result], ["a-shirt", "chambray"])

    def test_uploaded_image_and_resnet_embedding(self):
        photo = BytesIO()
        Image.new("RGB", (96, 128), "#557588").save(photo, format="PNG")
        photo.seek(0)
        vector = ResNetEncoder(weights=None).encode([load_image(photo)])
        self.assertEqual(tuple(vector.shape), (1, 2048))
        torch.testing.assert_close(vector.norm(dim=1), torch.ones(1))


if __name__ == "__main__":
    unittest.main()
