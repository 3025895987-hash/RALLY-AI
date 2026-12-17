"""Combine frame detections with contact, serve and final-bounce analysis."""

from pathlib import Path

from benchmark.mix_profile import refine

from . import contact_review, ordered, terminal_bounce


def analyze(folder, progress, corners=None):
    def finish_report(report, base, pose):
        reviewed = refine(ordered.with_overlay(report, pose), base, pose)
        return terminal_bounce.recover(reviewed, Path(folder)/'video.mp4', tracks=base.get('_tracks'))

    return contact_review.ordered(folder, progress, corners, postprocess=finish_report)
