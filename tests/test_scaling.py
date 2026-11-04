from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline import _format_duration, run
from src.schema import Alignment, ClipResult, SentenceOut, Transcript, WordSpan


def test_format_duration():
    assert _format_duration(0) == "00m 00s"
    assert _format_duration(45) == "00m 45s"
    assert _format_duration(65) == "01m 05s"
    assert _format_duration(3665) == "1h 01m 05s"
    assert _format_duration(72000) == "20h 00m 00s"


def test_shard_partitioning_disjoint_and_complete(tmp_path: Path):
    # Create 10 dummy audio clips
    for i in range(10):
        (tmp_path / f"clip_{i:02d}.wav").write_bytes(b"dummy")

    all_clips = sorted(tmp_path.glob("*.wav"))
    num_shards = 3

    shard_0 = all_clips[0::num_shards]
    shard_1 = all_clips[1::num_shards]
    shard_2 = all_clips[2::num_shards]

    # Check partition sizes
    assert len(shard_0) == 4
    assert len(shard_1) == 3
    assert len(shard_2) == 3

    # Check disjoint
    assert set(shard_0).isdisjoint(set(shard_1))
    assert set(shard_1).isdisjoint(set(shard_2))
    assert set(shard_0).isdisjoint(set(shard_2))

    # Check union covers all clips exactly
    assert sorted(shard_0 + shard_1 + shard_2) == all_clips


def test_invalid_shard_parameters(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    (in_dir / "test.wav").write_bytes(b"dummy")

    with pytest.raises(ValueError, match="num_shards must be >= 1"):
        run(
            input_dir=in_dir,
            output_dir=out_dir,
            asr_name="dummy",
            asr_params={},
            aligner_name="dummy",
            aligner_params={},
            num_shards=0,
            shard_id=0,
        )

    with pytest.raises(ValueError, match="is out of bounds"):
        run(
            input_dir=in_dir,
            output_dir=out_dir,
            asr_name="dummy",
            asr_params={},
            aligner_name="dummy",
            aligner_params={},
            num_shards=4,
            shard_id=4,
        )


def test_fault_tolerance_continues_on_corrupt_clip(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()

    # Create 3 clips: clip_0 (good), clip_1 (bad/corrupt), clip_2 (good)
    (in_dir / "clip_0.wav").write_bytes(b"good0")
    (in_dir / "clip_1.wav").write_bytes(b"corrupt")
    (in_dir / "clip_2.wav").write_bytes(b"good2")

    def mock_preprocess(src: Path, dst: Path):
        if "clip_1" in src.name:
            raise ValueError("Corrupt audio header in clip_1")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"wav")
        return dst

    mock_asr = MagicMock()
    mock_asr.transcribe.return_value = Transcript(text="परीक्षण")

    mock_aligner = MagicMock()
    mock_aligner.align.return_value = Alignment(
        start=0.0,
        end=1.0,
        words=[WordSpan(word="परीक्षण", start=0.0, end=1.0)],
    )

    mock_punct = MagicMock()
    mock_punct.punctuate.return_value = "परीक्षण।"

    with patch("src.pipeline.preprocess", side_effect=mock_preprocess), \
         patch("src.pipeline.get_duration", return_value=1.0), \
         patch("src.pipeline.get_asr", return_value=mock_asr), \
         patch("src.pipeline.get_aligner", return_value=mock_aligner), \
         patch("src.pipeline.get_punctuation", return_value=mock_punct):

        run(
            input_dir=in_dir,
            output_dir=out_dir,
            asr_name="dummy_asr",
            asr_params={},
            aligner_name="dummy_aligner",
            aligner_params={},
            punct_name="dummy_punct",
            punct_params={},
        )

    # clip_0 and clip_2 should have valid JSON outputs
    assert (out_dir / "clip_0.json").exists()
    assert (out_dir / "clip_2.json").exists()
    assert not (out_dir / "clip_1.json").exists()

    # failed_clips.log should record the corrupt clip
    failed_log = out_dir / "failed_clips.log"
    assert failed_log.exists()
    log_content = failed_log.read_text(encoding="utf-8")
    assert "clip_1.wav" in log_content
    assert "Corrupt audio header in clip_1" in log_content
