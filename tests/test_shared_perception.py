import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

from PIL import Image, ImageDraw

from agent_.shared_perception import (
    ACTOR_POLICY, COACH_POLICY, PerceptionPolicy, SharedFrame, experiment_policy,
)


def fixture(offset=0):
    im = Image.new("RGB", (640, 360), "black")
    draw = ImageDraw.Draw(im)
    draw.rectangle((120+offset, 80, 200+offset, 160), fill="white")
    draw.rectangle((440, 220, 480, 280), fill="red")
    output = BytesIO()
    im.save(output, "JPEG", quality=95)
    return output.getvalue()


class SharedPerceptionTests(unittest.TestCase):
    def test_passthrough(self):
        jpeg = fixture()
        frame = SharedFrame(jpeg, (640, 360))
        result = frame.represent(experiment_policy("E0"))
        self.assertIs(result.views[0].jpeg, jpeg)
        self.assertEqual(frame.decode_count, 0)

    def test_roles_share_decode_and_cache(self):
        frame = SharedFrame(fixture(), (640, 360))
        # Use a smaller coach view to force both requests through the same decode.
        coach = PerceptionPolicy(long_edge=480)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, c = list(pool.map(frame.represent, [ACTOR_POLICY, coach]))
        self.assertEqual(a.views[0].size, (320, 180))
        self.assertEqual(c.views[0].size, (480, 270))
        self.assertEqual(frame.decode_count, 1)
        self.assertIs(frame.represent(ACTOR_POLICY), a)
        self.assertEqual(frame.decode_count, 1)
        self.assertEqual(COACH_POLICY.long_edge, 640)

    def test_color_modes(self):
        frame = SharedFrame(fixture(), (640, 360))
        for color in ("rgb", "gray", "palette16", "binary"):
            result = frame.represent(PerceptionPolicy(long_edge=320, color=color))
            with Image.open(BytesIO(result.views[0].jpeg)) as im:
                self.assertEqual(im.size, (320, 180))
                self.assertEqual(im.mode, "L" if color in ("gray","binary") else "RGB")
        self.assertEqual(frame.decode_count, 1)

    def test_static_roi_transform(self):
        frame = SharedFrame(fixture(), (640, 360))
        result = frame.represent(PerceptionPolicy(static_rois=((100,50,300,150),), roi_edge=100))
        self.assertEqual(result.views[1].size, (100, 50))
        self.assertEqual(result.to_viewport(1, 0, 0), (100,50))
        self.assertEqual(result.to_viewport(1, 999,999), (299,149))
        with self.assertRaises(ValueError):
            result.to_viewport(3, 0,0)

    def test_symbolic_motion_and_hybrid(self):
        prev = SharedFrame(fixture(), (640,360))
        frame = SharedFrame(fixture(60), (640,360), previous_grid=prev.grayscale_grid())
        result = frame.represent(experiment_policy("E6"))
        self.assertGreaterEqual(len(result.views), 2)
        self.assertLessEqual(len(result.views), 3)
        self.assertEqual(len(result.symbols), 8)
        self.assertTrue(any(t[4] > 0 for t in result.symbols))
        self.assertEqual(frame.decode_count, 1)
        sym = frame.represent(experiment_policy("E5"))
        self.assertFalse(sym.views)
        self.assertEqual(len(sym.content_items()), 1)

    def test_adaptive_resolution_bounded(self):
        policy = PerceptionPolicy(long_edge=640, adaptive_edges=(160,320,640))
        frame = SharedFrame(fixture(), (640,360))
        self.assertIn(max(frame.represent(policy).views[0].size), policy.adaptive_edges)

    def test_profile_and_validation(self):
        frame = SharedFrame(fixture(), (640,360))
        timings = {}
        frame.represent(ACTOR_POLICY, timings=timings)
        self.assertEqual(timings["frame_decode_count"], 1)
        self.assertEqual(timings["image_pixels"], 320*180)
        frame.represent(ACTOR_POLICY, timings=timings)
        self.assertTrue(timings["perception_cache_hit"])
        self.assertEqual(timings["frame_decode_ms"], 0)
        with self.assertRaises(ValueError):
            frame.represent(PerceptionPolicy(static_rois=((0,0,999,999),)))
        with self.assertRaises(ValueError):
            PerceptionPolicy(roi_count=5)

    def test_no_fake_motion_across_reset(self):
        frame = SharedFrame(fixture(), (640,360))
        result = frame.represent(experiment_policy("E5"))
        self.assertTrue(all(t[4] is None for t in result.symbols))


if __name__ == "__main__":
    unittest.main()
