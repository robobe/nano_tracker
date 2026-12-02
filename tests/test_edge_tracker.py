import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import cv2

from examples.edge_debug import Replay, load_initial_box
from nanotracker.camera_motion import CameraPose, estimate_motion, map_box
from nanotracker.edge import Detection, EdgeTracker, _Frame, _History, _motion_gate
from nanotracker.edge_diagnostics import EdgeLog
from nanotracker.types import BoundingBox


BOX = BoundingBox(20, 20, 12, 16)
SEED = Detection(BOX, 3, 1.0)
IMAGE = np.zeros((64, 64, 3), dtype=np.uint8)


class FakeTracker:
    def init(self, image, box):
        self.box = box

    def update(self, image, *, search_box):
        return self.box, .99

    def appearance_similarity(self, image, box):
        return .90


class SlowProcessTracker(FakeTracker):
    def update(self, image, *, search_box):
        time.sleep(30)


def empty_detector(_):
    return []


def slow_model_factory():
    return SlowProcessTracker(), empty_detector


class EdgeTests(unittest.TestCase):
    def wait_for(self, predicate):
        deadline = time.monotonic() + 2
        while not predicate():
            if time.monotonic() > deadline:
                self.fail("The worker did not reach the expected state")
            time.sleep(.001)

    def test_pending_frames_do_not_wait_for_inference(self):
        entered, release = threading.Event(), threading.Event()
        processed = []

        class SlowTracker(FakeTracker):
            def update(self, image, *, search_box):
                processed.append(int(image[0, 0, 0]))
                entered.set()
                release.wait(2)
                return super().update(image, search_box=search_box)

        def detect(image):
            processed.append(int(image[0, 0, 0]))
            return []

        with EdgeTracker(SlowTracker(), detect, freshness_seconds=.2) as edge:
            try:
                edge.submit(0, 0., IMAGE, seed=SEED)
                self.wait_for(lambda: edge._snapshot is not None)
                edge.submit(1, 1 / 30, np.full_like(IMAGE, 1))
                self.assertTrue(entered.wait(1))
                results = [edge.submit(i, i / 30, np.full_like(IMAGE, i)) for i in range(2, 13)]
                self.assertEqual([r.frame_id for r in results], list(range(2, 13)))
                self.assertEqual(processed, [1])
                self.assertTrue(all(r.measurement_frame == 0 for r in results))
                self.assertEqual(results[-1].status, "lost")
                self.assertIsNotNone(results[-1].box)
            finally:
                release.set()
            self.wait_for(lambda: processed == [1, 12])

    def test_replay_applies_historical_measurement_at_capture_time(self):
        seed = _Frame(0, 0., IMAGE)
        older = _Frame(1, .03, IMAGE)
        newer = _Frame(2, .08, IMAGE)
        left = BOX._replace(x=21)
        right = BOX._replace(x=26)
        ordered = _History(seed, BOX, 1)
        delayed = _History(seed, BOX, 1)
        ordered.add(older, left)
        ordered.add(newer, right)
        delayed.add(newer, right)
        delayed.add(older, left)
        delayed.add(older, right)
        np.testing.assert_allclose(ordered.latest.predict(.1).mean, delayed.latest.predict(.1).mean)
        np.testing.assert_allclose(ordered.latest.predict(.1).covariance, delayed.latest.predict(.1).covariance)
        delayed.add(_Frame(3, 2., IMAGE), right)
        self.assertEqual(len(delayed.events), 1)
        delayed.add(_Frame(4, .5, IMAGE), left)
        self.assertEqual(len(delayed.events), 1)

    def test_selection_invalidates_in_flight_detection(self):
        entered, release = threading.Event(), threading.Event()

        def detect(_):
            entered.set()
            release.wait(2)
            return [SEED]

        with EdgeTracker(FakeTracker(), detect, freshness_seconds=.10) as edge:
            try:
                edge.submit(0, 0., IMAGE, seed=SEED)
                self.wait_for(lambda: edge._snapshot is not None)
                edge.submit(1, .2, IMAGE)
                self.assertTrue(entered.wait(1))
                edge.submit(2, .23, IMAGE, seed=SEED)
            finally:
                release.set()
            self.wait_for(lambda: edge._snapshot is not None)
            self.assertEqual(edge.submit(3, .26, IMAGE).measurement_frame, 2)

    def test_yolo_runs_only_when_lost_and_ambiguous_recovery_coasts(self):
        detections = [SEED]
        pixels = IMAGE.copy()
        pixels[:, :, 0] = np.arange(64)
        pixels[:, :, 1] = np.arange(64)[:, None]

        score = .1

        class FailingTracker(FakeTracker):
            def update(self, image, *, search_box):
                return BOX, score

        detector_calls = []

        def detect(crop):
            detector_calls.append(True)
            left, top = map(int, crop[0, 0, :2])
            return [Detection(d.box._replace(x=d.box.x-left, y=d.box.y-top), d.class_id, d.score)
                    for d in detections]

        with EdgeTracker(FailingTracker(), detect, freshness_seconds=.25) as edge:
            self.assertEqual(edge.submit(0, 0., IMAGE).status, "acquiring")
            edge.submit(1, .03, IMAGE, seed=SEED)
            self.wait_for(lambda: edge._snapshot is not None)
            edge.submit(2, .06, IMAGE)
            self.wait_for(lambda: edge._snapshot.rejections == 1)
            self.assertEqual(edge.submit(3, .09, IMAGE).status, "coasting")
            self.wait_for(lambda: edge._snapshot.rejections == 2)
            self.assertEqual(detector_calls, [])

            detections.append(Detection(BOX._replace(x=22), 3, .86))
            self.assertEqual(edge.submit(4, .12, pixels).status, "lost")
            self.wait_for(lambda: edge._snapshot.rejections == 3)
            self.assertEqual(detector_calls, [True])
            self.assertEqual(edge.submit(5, .15, IMAGE).measurement_frame, 1)
            self.wait_for(lambda: edge._snapshot.rejections == 4)
            detections.pop()
            edge.submit(6, .18, pixels)
            self.wait_for(lambda: edge._snapshot.frame_id == 6)
            np.testing.assert_allclose(edge._snapshot.state.box, BOX)
            score = .99
            self.assertEqual(edge.submit(7, .21, IMAGE).status, "lost")
            self.wait_for(lambda: edge.last_outcome.frame_id == 7)
            self.assertEqual(edge.last_outcome.engine, "nanotracker")
            self.assertEqual(edge._snapshot.confirmations, 1)
            edge.submit(8, .24, IMAGE)
            self.wait_for(lambda: edge.last_outcome.frame_id == 8)
            self.assertEqual(edge.last_outcome.engine, "nanotracker")
            self.assertEqual(edge.submit(9, .27, IMAGE).status, "tracking")
            self.assertEqual(detector_calls, [True, True])

    def test_low_prediction_iou_sends_next_frame_to_yolo(self):
        box = BoundingBox(20, 20, 12, 12)
        seed = Detection(box, 3, 1.)
        for dx, expected in ((4, "accepted"), (5, "tracker_prediction_iou_low")):
            with self.subTest(dx=dx):
                tracker = FakeTracker()
                tracker.update = Mock(return_value=(box._replace(x=box.x + dx), .99))
                detector = Mock(return_value=[])
                with EdgeTracker(tracker, detector) as edge:
                    edge.submit(0, 0., IMAGE, seed=seed)
                    self.wait_for(lambda: edge.idle)
                    edge.submit(1, .03, IMAGE)
                    self.wait_for(lambda: edge.idle)
                    self.assertEqual(edge.last_outcome.reason, expected)
                    result = edge.submit(2, .06, IMAGE)
                    self.wait_for(lambda: edge.idle)
                    if dx == 5:
                        self.assertEqual((result.status, result.measurement_frame), ("lost", 0))
                        self.assertEqual(edge.last_outcome.engine, "yolo")
                        detector.assert_called_once()
                    else:
                        self.assertEqual((result.status, result.measurement_frame), ("tracking", 1))
                        detector.assert_not_called()

    def test_stale_low_iou_cannot_mark_snapshot_recovering(self):
        entered, release = threading.Event(), threading.Event()

        class DelayedTracker(FakeTracker):
            def update(self, image, *, search_box):
                entered.set()
                release.wait(2)
                return BOX._replace(x=40), .99

        with EdgeTracker(DelayedTracker(), empty_detector) as edge:
            edge.submit(0, 0., IMAGE, seed=SEED)
            self.wait_for(lambda: edge.idle)
            try:
                edge.submit(1, .03, IMAGE)
                self.assertTrue(entered.wait(1))
                edge.submit(2, 1.1, IMAGE)
                edge.discard_pending()
            finally:
                release.set()
            self.wait_for(lambda: edge.idle)
            self.assertEqual(edge.last_outcome.reason, "measurement_too_old")
            self.assertFalse(edge._snapshot.recovering)
            self.assertEqual(edge._snapshot.rejections, 0)

    def test_appearance_verified_yolo_match_reseeds_nanotracker(self):
        class RecordingTracker(FakeTracker):
            def __init__(self):
                self.initialized_boxes = []
                self.score = .1

            def init(self, image, box):
                super().init(image, box)
                self.initialized_boxes.append(box)

            def update(self, image, *, search_box):
                return self.box, self.score

        tracker = RecordingTracker()

        def centered_detection(crop):
            height, width = crop.shape[:2]
            box = BoundingBox((width - BOX.width) / 2, (height - BOX.height) / 2,
                              BOX.width, BOX.height)
            return [Detection(box, SEED.class_id, .86)]

        with EdgeTracker(tracker, centered_detection, freshness_seconds=.4) as edge:
            edge.submit(0, 0., IMAGE, seed=SEED)
            self.wait_for(lambda: edge._snapshot is not None)
            edge.submit(1, .03, IMAGE)
            self.wait_for(lambda: edge._snapshot.rejections == 1)
            edge.submit(2, .06, IMAGE)
            self.wait_for(lambda: edge._snapshot.rejections == 2)
            edge.submit(3, .09, IMAGE)
            self.wait_for(lambda: edge.last_outcome.frame_id == 3)
            self.assertTrue(edge.last_outcome.accepted)
            self.assertEqual(edge.last_outcome.engine, "yolo")
            self.assertEqual(len(tracker.initialized_boxes), 2)
            self.assertTrue(tracker.initialized_boxes[1].width > 0)

    def test_unique_high_confidence_detection_can_pass_lower_appearance(self):
        class LowAppearanceTracker(FakeTracker):
            def appearance_similarity(self, image, box):
                return .43

        pixels = IMAGE.copy()
        pixels[:, :, 0] = np.arange(64)
        pixels[:, :, 1] = np.arange(64)[:, None]
        detection = Detection(BOX._replace(x=5, y=3), SEED.class_id, .77)
        with EdgeTracker(LowAppearanceTracker(), lambda _: [detection],
                         freshness_seconds=.2) as edge:
            state = _History(_Frame(0, 0., pixels), BOX, 1).latest
            details = {}
            candidate = edge._recover(pixels, SEED.class_id, state, details)
            self.assertEqual(candidate, BOX)
            self.assertEqual(details["reason"], "accepted_unique_high_confidence_detection")

    def test_strong_appearance_can_recover_candidate_outside_motion_gate(self):
        candidate = BoundingBox(27, 17, 10, 5)
        self.assertFalse(_motion_gate(_History(_Frame(0, 0., IMAGE), BOX, 1).latest, candidate))
        detection = Detection(candidate._replace(x=12, y=0), SEED.class_id, .65)
        with EdgeTracker(FakeTracker(), lambda _: [detection], freshness_seconds=.2) as edge:
            predicted = _History(_Frame(0, 0., IMAGE), BOX, 1).latest
            details = {}
            self.assertEqual(edge._recover(IMAGE, SEED.class_id, predicted, details), candidate)
            self.assertEqual(details["detections"][0]["reason"], "appearance_overrode_motion_gate")

    def test_yolo_rejects_size_mismatch_before_appearance_or_reseed(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        predicted_box = BoundingBox(902, 463, 46, 42)
        predicted = _History(_Frame(0, 0., frame), predicted_box, 1).latest
        tracker = FakeTracker()
        tracker.appearance_similarity = Mock(return_value=.99)
        detections = [
            Detection(BoundingBox(61, 75, 5.19, 10.51), 3, .525),
            Detection(BoundingBox(0, 39, 4.63, 7.36), 3, .264),
        ]
        with EdgeTracker(tracker, lambda _: detections) as edge:
            details = {}
            self.assertIsNone(edge._recover(frame, 3, predicted, details))
            self.assertEqual(details["rejected_candidates"], {"size_gate_failed": 2})
            self.assertIsNone(edge._recover(frame, 3, predicted, details, hint_box=predicted_box))
            self.assertEqual(details["rejected_candidates"], {"size_gate_failed": 2})
        tracker.appearance_similarity.assert_not_called()

    def test_yolo_uses_reference_when_prediction_has_shrunk(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        predicted = _History(_Frame(0, 0., frame), BoundingBox(600, 300, 6, 6), 1).latest
        tracker = FakeTracker()
        tracker.appearance_similarity = Mock(return_value=.99)
        detections = [Detection(BoundingBox(10, 10, 7.5, 6.4), 3, .314)]
        with EdgeTracker(tracker, lambda _: detections) as edge:
            details = {}
            self.assertIsNone(edge._recover(frame, 3, predicted, details, reference_size=(26, 22)))
            self.assertEqual(details["rejected_candidates"], {"size_gate_failed": 1})
            self.assertAlmostEqual(details["detections"][0]["area_ratio"], 48 / 572)
            tracker.appearance_similarity.assert_not_called()
            detections[:] = [Detection(BoundingBox(10, 10, 28, 24), 3, .9)]
            result = edge._recover(frame, 3, predicted, details, reference_size=(26, 22))
            self.assertEqual(result[2:], (28, 24))

    def test_yolo_reference_is_frozen_through_handoff(self):
        tracker = FakeTracker()
        healthy = BOX._replace(width=13)
        score = .99
        tracker.update = lambda image, *, search_box: (tracker.box, score)

        def detect(crop):
            h, w = crop.shape[:2]
            return [Detection(BoundingBox((w - 8) / 2, (h - 8) / 2, 8, 8), 3, .9)]
        with EdgeTracker(tracker, detect) as edge, patch.object(edge, "_recover", wraps=edge._recover) as recover:
            for frame_id in range(10):
                if frame_id == 1:
                    tracker.box = healthy
                if frame_id in (2, 7):
                    score = .1
                if frame_id == 5:
                    score = .99
                edge.submit(frame_id, frame_id * .03, IMAGE, seed=SEED if frame_id == 0 else None)
                self.wait_for(lambda: edge.idle)
                if frame_id == 6:
                    self.assertTrue(edge.last_outcome.accepted)
                    self.assertFalse(edge._snapshot.recovering)
            self.assertEqual([c.kwargs["reference_size"] for c in recover.call_args_list],
                             [healthy[2:], healthy[2:]])

    def test_camera_motion_estimates_rigid_transform_and_rejects_low_texture(self):
        gray = np.random.default_rng(2).integers(0, 256, (180, 320), dtype=np.uint8)
        expected = cv2.getRotationMatrix2D((160, 90), 3., 1.)
        expected[:, 2] += [9., -4.]
        moved = cv2.warpAffine(gray, expected, (320, 180))
        matrix, inliers, reason = estimate_motion(gray, moved, BOX, BOX, 80)
        self.assertEqual(reason, "accepted")
        self.assertGreaterEqual(inliers, 12)
        np.testing.assert_allclose(matrix[:2, :2], expected[:, :2], atol=.01)
        np.testing.assert_allclose(matrix[:2, 2], expected[:, 2], atol=1.)
        self.assertEqual(estimate_motion(np.zeros_like(gray), moved, None, None, 80)[2], "low_texture")

    def test_camera_pose_preserves_size_and_places_delayed_measurement_in_history(self):
        pose = CameraPose(1, .1, np.array([[0., -1., 100.], [1., 0., 10.], [0., 0., 1.]]))
        placed = map_box(BOX, pose)
        seed = _Frame(0, 0., None)
        history = _History(seed, BOX, 1.)
        history.add(_Frame(2, .2, None, pose), placed)
        history.add(_Frame(1, .1, None), BOX)
        np.testing.assert_allclose(history.latest.mean[4:6], (0., 0.), atol=1e-12)
        np.testing.assert_allclose(history.latest.in_frame(pose).box, placed)
        history.latest.mean[4:6] = (10., 0.)
        projected = history.latest.predict(.3).in_frame(pose)
        np.testing.assert_allclose(projected.mean[4:6], (0., 10.))
        np.testing.assert_allclose(projected.box[2:], BOX[2:])

    def test_camera_fit_does_not_block_submit_and_reseed_discards_old_pose(self):
        entered, release = threading.Event(), threading.Event()
        events = []
        matrix = np.eye(3)
        matrix[0, 2] = 5

        def slow_fit(*args):
            entered.set()
            release.wait(2)
            return matrix.copy(), 20, "accepted"

        class Log:
            def emit(self, event, **fields):
                if event == "camera_motion":
                    events.append(fields)

        with patch("nanotracker.camera_motion.estimate_motion", side_effect=slow_fit), EdgeTracker(
            FakeTracker(), empty_detector, camera_compensation=True, log=Log(),
        ) as edge:
            try:
                edge.submit(0, 0., IMAGE, seed=SEED)
                self.wait_for(lambda: bool(events) and edge.idle)
                edge.submit(1, .1, IMAGE)
                self.assertTrue(entered.wait(1))
                result = edge.submit(2, .2, IMAGE)
                self.assertEqual(result.frame_id, 2)
                self.assertFalse(release.is_set())
                edge.submit(3, .3, IMAGE, seed=SEED)
            finally:
                release.set()
            self.wait_for(lambda: any(e["frame_id"] == 3 for e in events) and edge.idle)
            self.assertIsNone(edge._camera_motion.pose())
            edge.submit(5, .8, IMAGE)
            self.wait_for(lambda: any(e["frame_id"] == 5 for e in events))
            self.assertEqual(events[-1]["reason"], "stale_pair")

    def test_kalman_area_changes_at_fixed_aspect_ratio(self):
        state = _History(_Frame(0, 0., IMAGE), BoundingBox(20, 30, 20, 10), 1).latest
        np.testing.assert_allclose(state.mean, [30, 35, 200, 2, 0, 0, 0])
        self.assertEqual(state.covariance.shape, (7, 7))
        state.mean[4:] = (5, -3, 100)

        predicted = state.predict(2.)
        np.testing.assert_allclose(predicted.mean, [40, 29, 400, 2, 5, -3, 100])
        self.assertAlmostEqual(predicted.box.width * predicted.box.height, 400)
        self.assertAlmostEqual(predicted.box.width / predicted.box.height, 2)

        corrected = predicted.correct(BoundingBox(30, 19, 20, 20))
        self.assertLess(corrected.mean[3], predicted.mean[3])
        self.assertEqual(corrected.predict(3.).mean[3], corrected.mean[3])

        state.mean[6] = -200
        self.assertGreater(state.predict(2.).box.width, 0)
        self.assertEqual(state.predict(2.).mean[6], 0)

    def test_motion_gate_checks_predicted_box_size(self):
        state = _History(_Frame(0, 0., IMAGE), BOX, 1).latest
        wrong_size = BOX._replace(width=40, height=40)
        self.assertFalse(_motion_gate(state, wrong_size))

    def test_yolo_crop_grows_with_covariance_and_clips_at_frame_edges(self):
        crops = []
        pixels = np.zeros((120, 160, 3), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(160)
        pixels[:, :, 1] = np.arange(120)[:, None]

        def detect(crop):
            crops.append((tuple(crop[0, 0, :2]), crop.shape[:2]))
            return []

        with EdgeTracker(FakeTracker(), detect, freshness_seconds=.2) as edge:
            state = _History(_Frame(0, 0., pixels), BOX, 1).latest
            state.covariance[0, 0] = state.covariance[1, 1] = 1
            edge._recover(pixels, 3, state)
            initial_height, initial_width = crops[-1][1]
            edge._recover(pixels, 3, state.predict(.25))
            self.assertGreater(crops[-1][1][0], initial_height)
            self.assertGreater(crops[-1][1][1], initial_width)
            edge._recover(pixels, 3, state.predict(10))
            self.assertLessEqual(crops[-1][1][0], 42)
            self.assertLessEqual(crops[-1][1][1], 56)
            at_edge = _History(_Frame(0, 0., pixels), BOX._replace(x=0, y=0), 1).latest
            edge._recover(pixels, 3, at_edge)
            self.assertEqual(crops[-1][0], (0, 0))
            offscreen = _History(_Frame(0, 0., pixels), BOX._replace(x=-100), 1).latest
            self.assertIsNone(edge._recover(pixels, 3, offscreen))
            self.assertEqual(len(crops), 4)

    def test_yolo_recovery_crop_extends_in_kalman_motion_direction(self):
        pixels = np.zeros((400, 400, 3), dtype=np.uint8)
        target = BoundingBox(180, 180, 20, 20)
        predicted = _History(_Frame(0, 0., pixels), target, 1).latest
        predicted.covariance.fill(0)
        predicted.mean[4] = 120
        predicted.mean[5] = -40
        with EdgeTracker(FakeTracker(), empty_detector, freshness_seconds=.2) as edge:
            details = {}
            edge._recover(pixels, 3, predicted, details)
            self.assertEqual(details["search_crop"], (171, 166, 50, 40))
            self.assertEqual(details["search_velocity"], (120., -40.))
            np.testing.assert_allclose(details["search_lead"], (21., 14.))
            np.testing.assert_allclose(details["search_trail"], (9., 6.))

            predicted.mean[4:6] *= -1
            edge._recover(pixels, 3, predicted, details)
            self.assertEqual(details["search_crop"], (159, 174, 50, 40))

            edge._recover(pixels, 3, predicted, details, hint_box=target)
            self.assertEqual(details["search_crop"], (175, 175, 30, 30))
            self.assertEqual(details["search_velocity_source"], "tracker_hint")

            predicted.mean[4:6] = (0, 0)
            edge._recover(pixels, 3, predicted, details)
            self.assertEqual(details["search_crop"], (170, 170, 40, 40))

            predicted.mean[0] = 10
            predicted.mean[4] = 120
            edge._recover(pixels, 3, predicted, details)
            self.assertEqual(details["search_crop"], (0, 170, 41, 40))

    def test_minimum_crop_can_grow_as_uncertainty_rises_and_box_shrinks(self):
        pixels = np.zeros((400, 400, 3), dtype=np.uint8)
        predicted = _History(_Frame(0, 0., pixels), BoundingBox(196, 196, 8, 8), 1).latest
        with EdgeTracker(FakeTracker(), empty_detector) as edge:
            details = {}
            edge._recover(pixels, 3, predicted, details, reference_size=(30, 20))
            self.assertEqual(details["search_crop"], (170, 180, 60, 40))
            self.assertEqual(details["search_minimum_size"], [60., 40.])
            predicted.mean[2] = 4
            predicted.covariance[0, 0] = predicted.covariance[1, 1] = 900
            edge._recover(pixels, 3, predicted, details, reference_size=(30, 20))
            self.assertEqual(details["search_crop"], (130, 130, 140, 140))
            self.assertEqual(details["search_uncertainty_margin"], [69., 69.])

    def test_multiple_yolo_detections_freeze_crop_size_and_follow_prediction(self):
        pixels = np.zeros((400, 400, 3), dtype=np.uint8)
        detections = [
            Detection(BoundingBox(5, 5, 12, 16), 3, .9),
            Detection(BoundingBox(40, 5, 12, 16), 3, .9),
        ]
        with EdgeTracker(FakeTracker(), lambda _: detections) as edge:
            predicted = _History(_Frame(0, 0., pixels), BoundingBox(190, 190, 20, 20), 1).latest
            details = {}
            edge._recover(pixels, 3, predicted, details, reference_size=(12, 16))
            self.assertEqual(details["valid_detection_count"], 2)
            frozen_size = (details["search_crop"][2], details["search_crop"][3])

            predicted.mean[0] += 30
            details = {}
            edge._recover(pixels, 3, predicted, details, reference_size=(12, 16),
                          frozen_crop_size=frozen_size)
            left, top, width, height = details["search_crop"]
            self.assertTrue(details["search_crop_frozen"])
            self.assertEqual((width, height), frozen_size)
            self.assertAlmostEqual(left + width / 2, predicted.box.x + predicted.box.width / 2, delta=.5)
            self.assertAlmostEqual(top + height / 2, predicted.box.y + predicted.box.height / 2, delta=.5)

            detections.pop()
            details = {}
            edge._recover(pixels, 3, predicted, details, reference_size=(12, 16))
            self.assertEqual(details["valid_detection_count"], 1)
            self.assertFalse(details["search_crop_frozen"])

    def test_yolo_crop_freeze_persists_until_recovery_then_clears(self):
        class AdjustableTracker(FakeTracker):
            score = .1

            def update(self, image, *, search_box):
                return self.box, self.score

        tracker = AdjustableTracker()
        crop_sizes = []
        detector_calls = 0

        def detect(crop):
            nonlocal detector_calls
            detector_calls += 1
            crop_sizes.append(crop.shape[1::-1])
            height, width = crop.shape[:2]
            box = BoundingBox((width - BOX.width) / 2, (height - BOX.height) / 2,
                              BOX.width, BOX.height)
            if detector_calls == 1:
                return [Detection(box, 3, .9), Detection(box._replace(x=box.x + 1), 3, .9)]
            if detector_calls == 2:
                tracker.score = .99
                return [Detection(box, 3, .9)]
            return []

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "edge.jsonl"
            with EdgeLog(path, backend="test", models={}) as log:
                with EdgeTracker(tracker, detect, freshness_seconds=.4, log=log) as edge:
                    edge.submit(0, 0., IMAGE, seed=SEED)
                    self.wait_for(lambda: edge.idle)
                    for frame_id in (1, 2, 3, 4, 5, 6, 7):
                        edge.submit(frame_id, frame_id / 30, IMAGE)
                        self.wait_for(lambda frame_id=frame_id: edge.last_outcome.frame_id == frame_id)
                    self.assertEqual(edge._status(edge._snapshot, 7 / 30), "tracking")
                    tracker.score = .1
                    for frame_id in (8, 9, 10):
                        edge.submit(frame_id, frame_id / 30, IMAGE)
                        self.wait_for(lambda frame_id=frame_id: edge.last_outcome.frame_id == frame_id)
            decisions = [json.loads(line) for line in path.read_text().splitlines()
                         if '"event": "measurement_decision"' in line]

        yolo_decisions = [item for item in decisions if item["engine"] == "yolo"]
        self.assertEqual(len(yolo_decisions), 3)
        self.assertEqual(yolo_decisions[0]["valid_detection_count"], 2)
        self.assertTrue(yolo_decisions[0]["search_crop_freeze_activated"])
        self.assertEqual(crop_sizes[0], crop_sizes[1])
        self.assertTrue(yolo_decisions[1]["search_crop_frozen"])
        self.assertFalse(yolo_decisions[2]["search_crop_frozen"])

    def test_yolo_retries_around_recent_motion_gate_rejection(self):
        seed = Detection(BoundingBox(100, 100, 12, 16), 3, 1.)
        hint = BoundingBox(60, 100, 12, 16)
        pixels = np.zeros((200, 200, 3), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(200)
        pixels[:, :, 1] = np.arange(200)[:, None]
        crops = []

        class TurningTracker(FakeTracker):
            def update(self, image, *, search_box):
                return hint, .99

        def detect(crop):
            left, top = map(int, crop[0, 0, :2])
            crops.append((left, top))
            if not left <= hint.x < left + crop.shape[1]:
                return []
            local = hint._replace(x=hint.x - left, y=hint.y - top)
            return [Detection(local, seed.class_id, .85)]

        with patch("nanotracker.edge_config.TRACKER_MIN_PREDICTION_IOU", 0.), EdgeTracker(
            TurningTracker(), detect,
        ) as edge:
            for frame_id in range(4):
                edge.submit(frame_id, frame_id * .03, pixels, seed=seed if frame_id == 0 else None)
                self.wait_for(lambda f=frame_id: edge.last_outcome is not None
                              and edge.last_outcome.frame_id == f)
            self.assertEqual(len(crops), 2)
            self.assertEqual(edge.last_outcome.handoff_box, hint)
            self.assertEqual(edge.last_outcome.reason, "awaiting_nanotracker_confirmation")

    def test_stall_boundary_and_process_reseed(self):
        with patch("nanotracker.edge.monotonic", return_value=0.) as clock, EdgeTracker(
            inference_factory=slow_model_factory,
        ) as edge:
            # Keep the parent scheduler and process deadline on the same monotonic clock.
            clock.side_effect = time.monotonic
            edge.submit(0, 0., IMAGE, seed=SEED)
            self.wait_for(lambda: edge.last_outcome is not None)
            self.assertTrue(edge.last_outcome.accepted)
            with patch("nanotracker.edge_config.INFERENCE_STALL_SECONDS", 1.0):
                edge.submit(1, .03, IMAGE)
                self.wait_for(lambda: not edge.idle and edge._inference is not None)
                started = edge._inference[0]
                clock.side_effect = None
                clock.return_value = started + .999
                self.assertNotEqual(edge.submit(2, .06, IMAGE).status, "stalled")
                clock.return_value = started + 1.
                self.assertEqual(edge.submit(3, .09, IMAGE).status, "stalled")
                clock.side_effect = time.monotonic
                self.wait_for(lambda: edge.last_outcome.reason == "inference_stalled")
            self.assertEqual(edge.submit(4, .12, IMAGE).status, "acquiring")
            edge.submit(5, .15, IMAGE, seed=SEED)
            self.wait_for(lambda: edge.last_outcome.frame_id == 5)
            self.assertTrue(edge.last_outcome.accepted)

    def test_jsonl_recovery_trace(self):
        def detect(crop):
            height, width = crop.shape[:2]
            box = BOX._replace(x=(width - BOX.width) / 2, y=(height - BOX.height) / 2)
            return [Detection(box, SEED.class_id, SEED.score)]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "trace.jsonl")
            with EdgeLog(path, backend="test", models={}) as log, EdgeTracker(
                FakeTracker(), detect, freshness_seconds=.10, log=log,
            ) as edge:
                for frame_id, timestamp in enumerate((0., .2, .23)):
                    result = edge.submit(frame_id, timestamp, IMAGE,
                                         seed=SEED if frame_id == 0 else None)
                    self.wait_for(lambda: edge.last_outcome is not None
                                  and edge.last_outcome.frame_id == frame_id)
                    if frame_id == 1:
                        self.assertEqual(edge.last_outcome.engine, "yolo")
                        self.assertIsNotNone(edge.last_outcome.yolo_search_crop)
                        self.assertIsNotNone(edge.last_outcome.handoff_box)
                    if frame_id == 2:
                        self.assertEqual(edge.last_outcome.handoff_count, 1)
                self.assertEqual(result.status, "lost")
                self.assertEqual(edge.submit(3, .26, IMAGE).status, "lost")
                self.wait_for(lambda: edge.last_outcome.frame_id == 3)
                self.assertEqual(edge.submit(4, .29, IMAGE).status, "tracking")
            records = [json.loads(line) for line in path.read_text().splitlines()]
        decisions = {r["frame_id"]: r for r in records if r["event"] == "measurement_decision"}
        self.assertEqual(decisions[1]["reason"], "awaiting_nanotracker_confirmation")
        self.assertIn("search_crop", decisions[1])
        self.assertEqual(decisions[2]["tracker_box"], list(BOX))
        self.assertEqual(decisions[2]["engine"], "nanotracker")
        self.assertEqual(decisions[2]["reason"], "awaiting_more_confirmations")
        self.assertEqual(records[0]["event"], "run_started")
        self.assertEqual([r["sequence"] for r in records], list(range(1, len(records) + 1)))

    def test_slow_log_writer_does_not_block_submission(self):
        entered, release = threading.Event(), threading.Event()
        dumps = json.dumps

        def slow_dumps(*args, **kwargs):
            entered.set()
            release.wait(2)
            return dumps(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch(
            "nanotracker.edge_config.LOG_QUEUE_CAPACITY", 2,
        ), patch("nanotracker.edge_diagnostics.json.dumps", side_effect=slow_dumps):
            path = Path(directory, "trace.jsonl")
            with EdgeLog(path, backend="test", models={}) as log, EdgeTracker(
                FakeTracker(), empty_detector, log=log,
            ) as edge:
                try:
                    self.assertTrue(entered.wait(1))
                    self.assertEqual([edge.submit(i, i / 30, IMAGE).frame_id for i in range(20)],
                                     list(range(20)))
                    self.assertFalse(release.is_set())
                    self.assertGreater(log._dropped, 0)
                finally:
                    release.set()
                self.wait_for(lambda: log._queue.empty())
                log.emit("test_marker")
            records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertGreater(records[-1]["dropped_records"], 0)

    def test_replay_measures_playback_fps_and_clears_it_on_pause(self):
        capture = Mock()
        capture.get.return_value = 30
        edge = Mock(last_outcome=None)
        replay = Replay(capture, edge, SEED.class_id)
        replay.next_due = 0
        with patch.object(replay, "advance"):
            for now in (0., .1, .2):
                replay.tick(now)
        self.assertEqual(replay.playback_fps, 10)
        replay.pause()
        self.assertEqual(replay.playback_fps, 0)

    def test_replay_seeds_frame_zero_from_annotation_without_roi_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.csv"
            path.write_text("frame,x,y,width,height\n0,20,20,12,16\n1,ignored\n")
            box = load_initial_box(path)
        capture = Mock()
        capture.read.return_value = (True, IMAGE)
        capture.get.side_effect = lambda prop: 30 if prop == cv2.CAP_PROP_FPS else 0
        with EdgeTracker(FakeTracker(), empty_detector) as edge:
            replay = Replay(capture, edge, SEED.class_id)
            replay.pause()
            with patch("examples.edge_debug.cv2.selectROI") as select:
                replay.advance(step=True, seed_next=True, seed_box=box)
            select.assert_not_called()
            self.wait_for(lambda: edge.idle)
            self.assertEqual(replay.frame_id, 0)
            self.assertEqual(replay.annotation_box, BOX)
            np.testing.assert_allclose(edge._snapshot.state.box, BOX)

    def test_replay_pause_step_and_rearm_on_confirmed_tracking(self):
        class Capture:
            reads = 0

            def read(self):
                self.reads += 1
                return True, np.full_like(IMAGE, self.reads)

            def get(self, prop):
                return 30 if prop == cv2.CAP_PROP_FPS else (self.reads - 1) * 1000 / 30

        entered, release = threading.Event(), threading.Event()

        class ReplayTracker(FakeTracker):
            def update(self, image, *, search_box):
                value = image[0, 0, 0]
                if value == 2:
                    entered.set()
                    release.wait(2)
                return BOX, .1 if value in (2, 3, 9, 10) else .99

        capture = Capture()
        def centered_detection(crop):
            height, width = crop.shape[:2]
            box = BoundingBox((width - BOX.width) / 2, (height - BOX.height) / 2,
                              BOX.width, BOX.height)
            return [Detection(box, SEED.class_id, .86)]

        with EdgeTracker(ReplayTracker(), centered_detection) as edge:
            replay = Replay(capture, edge, SEED.class_id)
            replay.pause()
            with patch("examples.edge_debug.cv2.selectROI", return_value=BOX):
                replay.advance(step=True, seed_next=True)
            self.wait_for(lambda: edge.idle)
            replay.tick(0)
            try:
                replay.advance(step=True)
                self.assertTrue(entered.wait(1))
                replay.advance(step=True)
                self.assertEqual(capture.reads, 2)
            finally:
                release.set()
            self.wait_for(lambda: edge.idle)
            replay.tick(0)
            self.assertIn("low_tracker_score", replay.message)
            replay.resume()
            replay.advance()
            self.wait_for(lambda: edge.idle)
            replay.advance()
            self.assertTrue(replay.paused)
            self.assertEqual(capture.reads, 4)
            replay.tick(replay.next_due + 1)
            self.assertEqual(capture.reads, 4)
            replay.advance(step=True)
            self.wait_for(lambda: edge.idle)
            replay.tick(0)
            self.assertEqual(capture.reads, 5)
            replay.resume()
            replay.advance()
            self.assertFalse(replay.paused)
            self.wait_for(lambda: edge.idle)
            replay.advance()
            self.assertEqual(replay.result.status, "lost")
            self.wait_for(lambda: edge.idle)
            replay.advance()
            self.assertEqual(replay.result.status, "tracking")
            self.wait_for(lambda: edge.idle)
            replay.advance()
            self.wait_for(lambda: edge.idle)
            replay.advance()
            self.wait_for(lambda: edge.idle)
            replay.advance()
            self.assertTrue(replay.paused)


if __name__ == "__main__":
    unittest.main()
