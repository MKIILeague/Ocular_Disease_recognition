"""Focus geometry and headless render checks."""

import unittest

import numpy as np
from PIL import Image, ImageDraw

from scripts.visual_annotator import HEATMAP, HEAT_POINTER, ORIGINAL, POINTER, prepare_attribution, render_attribution


def fundus(size: tuple[int, int]) -> Image.Image:
    photo = Image.new("RGB", size)
    w, h = size
    ImageDraw.Draw(photo).ellipse((w * .09, h * .08, w * .91, h * .92), fill="#9D522A")
    return photo


class VisualAnnotatorTests(unittest.TestCase):
    def test_selects_inner_peak_and_warns_on_border_energy(self) -> None:
        photo = fundus((240, 180))
        heat = np.zeros((180, 240), np.float32)
        heat[:10] = 5
        heat[65:83, 140:158] = 1
        heat[74, 150] = 1.5
        view = prepare_attribution(photo, heat, (0, 0, *photo.size))
        self.assertTrue(view.focus.border_warning)
        self.assertEqual(view.focus.normalized_xy, (150 / 240, 74 / 180))
        self.assertEqual(float(view.heat[:10].sum()), 0)

    def test_flat_empty_and_border_only_maps_do_not_create_a_focus(self) -> None:
        photo = fundus((224, 224))
        border = np.zeros((224, 224))
        border[:10] = 2
        for heat in (np.zeros_like(border), np.ones_like(border), border):
            view = prepare_attribution(photo, heat, (0, 0, *photo.size))
            self.assertIsNone(view.focus.normalized_xy)
            result, visible = render_attribution(view, POINTER)
            self.assertFalse(visible)
            np.testing.assert_array_equal(result, photo)

    def test_crop_alignment_and_four_render_modes(self) -> None:
        for size in ((224, 224), (1024, 768)):
            with self.subTest(size=size):
                photo = fundus(size)
                w, h = size
                heat = np.zeros((100, 100), np.float32)
                heat[37:54, 55:72] = 1
                heat[45, 64] = 1.5
                view = prepare_attribution(photo, heat, (w // 4, h // 4, 3 * w // 4, 3 * h // 4))
                self.assertIsNotNone(view.focus.normalized_xy)
                nx, ny = view.focus.normalized_xy
                self.assertAlmostEqual(nx, .57, delta=.02)
                self.assertAlmostEqual(ny, .475, delta=.02)
                original, _ = render_attribution(view, ORIGINAL, zoom=2)
                for mode in (POINTER, HEAT_POINTER, HEATMAP):
                    image, visible = render_attribution(view, mode, zoom=2)
                    self.assertTrue(visible)
                    self.assertEqual(image.size, original.size)
                    self.assertTrue(np.any(np.asarray(image) != np.asarray(original)))
                pointer, _ = render_attribution(view, POINTER, zoom=2, arrow=False, ring=False)
                np.testing.assert_array_equal(pointer, original)

    def test_zoom_outside_focus_leaves_unmarked_photo(self) -> None:
        photo = fundus((240, 240))
        heat = np.zeros((240, 240), np.float32)
        heat[112:128, 32:48] = 1
        view = prepare_attribution(photo, heat, (0, 0, *photo.size))
        self.assertIsNotNone(view.focus.normalized_xy)
        pointer, visible = render_attribution(view, POINTER, zoom=3)
        original, _ = render_attribution(view, ORIGINAL, zoom=3)
        self.assertFalse(visible)
        np.testing.assert_array_equal(pointer, original)


if __name__ == "__main__":
    unittest.main()
