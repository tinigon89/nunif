import threading
import unittest
from types import SimpleNamespace

from iw3 import utils as IW3U
from iw3.desktop.utils import ADJUSTABLE_PARAMS, adjust_param


class FakeDepthModel:
    def __init__(self, metric=False):
        self.metric = metric

    def is_metric(self):
        return self.metric

    def loaded(self):
        return True


class FakeConvergenceModel:
    def __init__(self, convergence):
        self.convergence = convergence


def make_args(depth_model=None, convergence_model=None, **values):
    state = {"args_lock": threading.Lock(), "depth_model": depth_model, "convergence_model": convergence_model}
    base = dict(divergence=1.0, convergence=0.5, foreground_scale=0.0, edge_dilation=2, mapper="auto")
    base.update(values)
    return SimpleNamespace(state=state, **base)


class AdjustParamTest(unittest.TestCase):
    def test_param_table_has_steps_and_labels(self):
        self.assertEqual(ADJUSTABLE_PARAMS["divergence"].step, 0.1)
        self.assertEqual(ADJUSTABLE_PARAMS["convergence"].step, 0.1)
        self.assertEqual(ADJUSTABLE_PARAMS["foreground_scale"].step, 0.5)
        self.assertEqual(ADJUSTABLE_PARAMS["divergence"].label, "3D Strength")
        self.assertEqual(ADJUSTABLE_PARAMS["convergence"].label, "Convergence")
        self.assertEqual(ADJUSTABLE_PARAMS["foreground_scale"].label, "Foreground Scale")

    def test_divergence_step_rounded_and_clamped(self):
        args = make_args(divergence=1.1)
        self.assertEqual(adjust_param(args, "divergence", 0.1), 1.2)
        self.assertEqual(args.divergence, 1.2)
        self.assertEqual(adjust_param(make_args(divergence=0.05), "divergence", -0.1), 0.0)
        self.assertEqual(adjust_param(make_args(divergence=9.95), "divergence", 0.1), 10.0)

    def test_convergence_clamped_to_unit_range(self):
        self.assertEqual(adjust_param(make_args(convergence=0.95), "convergence", 0.1), 1.0)
        self.assertEqual(adjust_param(make_args(convergence=0.05), "convergence", -0.1), 0.0)
        self.assertEqual(adjust_param(make_args(convergence=0.5), "convergence", 0.1), 0.6)

    def test_convergence_also_updates_auto_convergence_model(self):
        # convergence-mode sod_v1 reads the offset from the convergence model, not args
        cm = FakeConvergenceModel(0.5)
        args = make_args(convergence=0.5, convergence_model=cm)
        adjust_param(args, "convergence", -0.1)
        self.assertEqual(cm.convergence, 0.4)

    def test_foreground_scale_clamped_and_mapper_updated(self):
        dm = FakeDepthModel(metric=False)
        args = make_args(depth_model=dm, foreground_scale=0.0)
        self.assertEqual(adjust_param(args, "foreground_scale", 0.5), 0.5)
        self.assertEqual(args.foreground_scale, 0.5)
        self.assertEqual(args.mapper, IW3U.resolve_mapper_name(mapper=None, foreground_scale=0.5, metric_depth=False))
        self.assertTrue(args.state["mapper_overridden"])
        self.assertEqual(adjust_param(make_args(depth_model=dm, foreground_scale=2.8), "foreground_scale", 0.5), 3.0)
        self.assertEqual(adjust_param(make_args(depth_model=dm, foreground_scale=-2.8), "foreground_scale", -0.5), -3.0)

    def test_foreground_scale_without_depth_model_keeps_mapper(self):
        args = make_args(depth_model=None, foreground_scale=0.0, mapper="auto")
        adjust_param(args, "foreground_scale", 0.5)
        self.assertEqual(args.mapper, "auto")

    def test_unknown_param_raises(self):
        with self.assertRaises(KeyError):
            adjust_param(make_args(), "nope", 0.1)


if __name__ == "__main__":
    unittest.main()
