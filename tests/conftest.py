"""Hypothesis profiles.

ci    (default) derandomized, 150 examples: a failure always reproduces, so a red build is actionable.
hunt  2000 random examples per property: run before submitting to look for new counter-examples
      (HYPOTHESIS_PROFILE=hunt make test-hunt). Anything it finds should become an explicit test.
"""
import os

from hypothesis import HealthCheck, settings

_common = dict(deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
settings.register_profile("ci", max_examples=150, derandomize=True, **_common)
settings.register_profile("hunt", max_examples=2000, **_common)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))
