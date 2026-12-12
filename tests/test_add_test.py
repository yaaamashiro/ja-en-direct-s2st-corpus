import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from s2st_corpus import external, kokoro_backend, runner
from s2st_corpus.audio import atomic_write_wav, sha256_file
from s2st_corpus.config import load_config
from s2st_corpus.input_index import reset_indexes
from s2st_corpus.manifest import read_jsonl, write_checkpoint


PROFILE = Path("configs/production-kokoro-jparacrawl-l4.yaml")


def test_three_split_profile():
    old = load_config(PROFILE)
    new = load_config(PROFILE.with_stem(PROFILE.stem + "-302k"))
    assert old.prepare.expected_test_pairs == 0
    assert new.prepare.expected_total_pairs == 302000
    assert (new.prepare.expected_train_pairs, new.prepare.expected_dev_pairs,
            new.prepare.expected_test_pairs) == (298000, 2000, 2000)
    assert old.run.output_dir != new.run.output_dir
    assert old.smoke.output_dir != new.smoke.output_dir
    assert old.tts == new.tts and old.asr == new.asr and old.qc == new.qc


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    m = SimpleNamespace(**runpy.run_path("notebooks/migrate_add_test.py"))
    project = tmp_path / "ja-en-direct-s2st-corpus"
    project.mkdir()
    base = project / "kokoro-jparacrawl-l4"
    source = tmp_path / "jparacrawl-filtering/outputs/text-corpus"
    v2 = source.with_name("text-corpus-v2")
    rows = [dict(pair_id=f"p{i}", split=s, length_bin=i, corpus="jparacrawl_v3_filtered",
                 ja_text=f"日本語{i}", en_text=f"English {i}")
            for i, s in enumerate(("dev", "train", "test", "test"))]
    config = yaml.safe_load(PROFILE.read_text())
    config["run"].update(input_jsonl=str(source / "manifest.jsonl"), output_dir=str(base), num_shards=1)
    config["prepare"].update(manifest=config["run"]["input_jsonl"], summary=str(source / "summary.json"),
                             expected_total_pairs=2, expected_train_pairs=1, expected_dev_pairs=1)
    config["tts"]["worker_count"] = 4
    path = project / "kokoro-jparacrawl-l4-config.yaml"
    path.write_text(yaml.safe_dump(config))
    old = load_config(path)
    write_checkpoint(old.run.input_jsonl, rows[:2])
    info = dict(complete=True, corpus=rows[0]["corpus"], total_pairs=2, train_pairs=1,
                dev_pairs=1, test_pairs=0, output_sha256=sha256_file(old.run.input_jsonl))
    external.write_json(old.prepare.summary, info)
    write_checkpoint(v2 / "manifest.jsonl", rows)
    write_checkpoint(v2 / "test.jsonl", rows[2:])
    info.update(total_pairs=4, test_pairs=2, source_sha256=info["output_sha256"],
                output_sha256=sha256_file(v2 / "manifest.jsonl"), test_sha256=sha256_file(v2 / "test.jsonl"),
                legacy_prefix_bytes=old.run.input_jsonl.stat().st_size, training_text="normalized",
                split_method="append_dev_matched_v1", provenance={"legacy_summary_sha256": sha256_file(old.prepare.summary)})
    external.write_json(v2 / "summary.json", info)
    monkeypatch.setattr(external, "version", lambda name: "0.9.4")
    monkeypatch.setattr(kokoro_backend, "dictionary_identity", lambda: {})
    monkeypatch.setattr(runner, "gpu_preflight", lambda c: {})
    generated = []

    def synth(c, name, records, attempt, targets, checkpoint):
        for row in records:
            for lang in m.LANGS:
                if row["attempts"][lang]:
                    continue
                generated.append(row["pair_id"])
                wav = runner._paths(c, name, row["pair_id"], lang, 0)[1]
                atomic_write_wav(wav, np.full(16000, .02 * (row["length_bin"] + 1)), 16000, "PCM_16")
                row["attempts"][lang].append(dict(attempt=0, generation_status="ok", duration=1,
                                                  wav_16k=str(wav), sha256=sha256_file(wav)))
        write_checkpoint(checkpoint, records)

    def qc(c, records, attempt, checkpoint):
        for row in records:
            for lang in m.LANGS:
                error = .25 if row["pair_id"] == "p3" and lang == "ja" else 0
                row["attempts"][lang][0].update(qc_pass=error == 0, metric=error, asr_text="word",
                                                **{"cer" if lang == "ja" else "wer": error})

    monkeypatch.setattr(runner, "_generate_missing", synth)
    monkeypatch.setattr(runner, "_qc_unchecked", qc)
    runner.run_shard(old, 0)
    report = runner.consolidate(old)
    report["invocations"][0]["gpu"] = "NVIDIA L4"
    legacy = base / m.RELEASE
    external.write_json(legacy / "summary.json", report)
    m.COUNTS.update(train=1, dev=1, test=2)
    m.ACCEPTED.update(train=1, dev=1)
    m.FROZEN.update({p.name: sha256_file(p) for p in legacy.iterdir()})
    generated.clear()
    yield m, legacy, project / "migration-add-test" / m.RELEASE, v2, generated
    reset_indexes()
    external.reset_external_cache()


def test_append_and_resume(corpus, tmp_path, monkeypatch):
    m, legacy, out, v2, generated = corpus
    original = runner._qc_unchecked
    def interrupt(c, records, *args):
        if records:
            raise KeyboardInterrupt
    monkeypatch.setattr(runner, "_qc_unchecked", interrupt)
    with pytest.raises(KeyboardInterrupt):
        m.migrate(tmp_path)
    assert generated and not (out / "summary.json").exists()
    monkeypatch.setattr(runner, "_qc_unchecked", original)
    report = m.migrate(tmp_path)
    assert report["test"]["accepted"] == 1 and report["test"]["rejected"] == 1
    assert report["test"]["ja_hours"] == pytest.approx(1 / 3600)
    assert report["dev_test_comparison"]["test"]["before"]["cer"]["n"] == 2
    assert report["dev_test_comparison"]["test"]["after"]["cer"]["n"] == 1
    for name, digest in m.FROZEN.items():
        assert sha256_file(legacy / name) == digest
        if name in ("train.jsonl", "dev.jsonl"):
            assert sha256_file(out / name) == digest
    for name in ("all.jsonl", "accepted.jsonl"):
        assert (out / name).read_bytes().startswith((legacy / name).read_bytes())
    assert [r["pair_id"] for r in read_jsonl(out / "accepted.jsonl")] == ["p0", "p1", "p2"]
    assert read_jsonl(out / "test.jsonl")[0]["pair_id"] == "p2"
    assert m.migrate(tmp_path)["release_sha256"] == report["release_sha256"]
    assert sorted(generated) == ["p2", "p2", "p3", "p3"]


@pytest.mark.parametrize("problem", ["ja", "en", "id", "prefix", "suffix", "missing", "old", "runtime"])
def test_fail_before_synthesis(corpus, tmp_path, problem, monkeypatch):
    m, legacy, out, v2, generated = corpus
    rows = read_jsonl(v2 / "manifest.jsonl")
    if problem in ("ja", "en"):
        rows[2][problem + "_text"] = rows[0][problem + "_text"]
    elif problem == "id":
        rows[2]["pair_id"] = rows[1]["pair_id"]
    elif problem == "prefix":
        rows[:2] = reversed(rows[:2])
    elif problem == "old":
        (legacy / "train.jsonl").write_bytes(b"")
    elif problem == "missing":
        Path(read_jsonl(legacy / "dev.jsonl")[0]["ja_wav_16k"]).unlink()
    elif problem == "runtime":
        monkeypatch.setattr(kokoro_backend, "dictionary_identity", lambda: {"different": True})
    write_checkpoint(v2 / "manifest.jsonl", rows)
    write_checkpoint(v2 / "test.jsonl", rows[2:] if problem != "suffix" else rows[2:3])
    info = m.read(v2 / "summary.json")
    info.update(output_sha256=sha256_file(v2 / "manifest.jsonl"), test_sha256=sha256_file(v2 / "test.jsonl"))
    external.write_json(v2 / "summary.json", info)
    with pytest.raises((RuntimeError, ValueError)):
        m.migrate(tmp_path)
    assert not generated and not (out / "summary.json").exists()
