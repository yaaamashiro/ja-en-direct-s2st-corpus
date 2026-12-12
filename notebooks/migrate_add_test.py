"""One-off companion to colab_migrate_add_test.ipynb. No writes to the old corpus."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import os

import numpy as np

from s2st_corpus import external, runner
from s2st_corpus.audio import sha256_file
from s2st_corpus.config import load_config
from s2st_corpus.input_index import file_stamp, index_for_config, reset_indexes
from s2st_corpus.integrity import validate_records
from s2st_corpus.manifest import stable_shard
from s2st_corpus.metrics import AttemptMetrics
from s2st_corpus.release import _wav_inventory

# SHA-256 from Drive metadata for the completed 128-shard release.
FROZEN = {
    "summary.json": "f4aa907b01d25f5661e47d3a5ead0163a6eac51e37e790ae0e79c311ca674e51",
    "all.jsonl": "9f0db1e5ce208a9f5b16eb09748f79064df901d855408cd2443ed2a4bcc6c2f0",
    "accepted.jsonl": "d1228ef26f829a20cf34c329176cae1ad71ff92c86215f8a5a5fe066d158bf88",
    "train.jsonl": "f48b2e06f2e0ef5acd066d12a149ad479f5212a935c2404c054099b565695ae9",
    "dev.jsonl": "705d6d8634e4087d0dfe0837f1e7012324c874da32e4a2a685b01ee10fd83eb6",
    "test.jsonl": sha256(b"").hexdigest(),
}
COUNTS = {"train": 298000, "dev": 2000, "test": 2000}
ACCEPTED = {"train": 216312, "dev": 1453}
RELEASE = Path("manifests/releases")
LANGS = ("ja", "en")


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_inputs(old, combined):
    """The migration export is byte-for-byte old manifest + test.jsonl."""
    source = external.validate_external(old)
    full = external.validate_external(combined)
    summary = read(combined.prepare.summary)
    test = combined.prepare.manifest.with_name("test.jsonl")
    require(summary["split_method"] == "append_dev_matched_v1"
            and summary["source_sha256"] == source["manifest_sha256"]
            and summary["provenance"]["legacy_summary_sha256"] == source["summary_sha256"]
            and summary["legacy_prefix_bytes"] == old.run.input_jsonl.stat().st_size
            and summary["training_text"] == "normalized", "Wrong upstream migration or source")
    with combined.prepare.manifest.open("rb") as stream:
        with old.run.input_jsonl.open("rb") as original:
            for block in iter(lambda: original.read(1024 * 1024), b""):
                require(stream.read(len(block)) == block, "Train/dev bytes or order changed")
        suffix = stream.read()
    require(suffix == test.read_bytes() and sha256(suffix).hexdigest() == summary["test_sha256"],
            "Test suffix or SHA256 mismatch")
    # ID uniqueness is enforced by the combined SQLite index. Both sides are
    # already normalized by the exporter. Never change text for synthesis.
    seen = {lang: set() for lang in LANGS}
    for pair in index_for_config(combined).iter_rows():
        for lang in LANGS:
            text = pair[lang + "_text"]
            require(text not in seen[lang], f"Duplicate {lang} text at {pair['pair_id']}")
            seen[lang].add(text)
    return full, summary["test_sha256"]


def test_profile(old, root, test, digest):
    # A separate external input satisfies the normal run identity checks
    # without relaxing the smoke subset size limit or touching old settings.
    summary = root / "test-input-summary.json"
    data = dict(complete=True, corpus=old.prepare.expected_corpus, output_sha256=digest,
                total_pairs=COUNTS["test"], train_pairs=0, dev_pairs=0, test_pairs=COUNTS["test"])
    if summary.exists():
        require(read(summary) == data, "Different test input in migration directory")
    else:
        external.write_json(summary, data)
    return replace(old,
        prepare=replace(old.prepare, manifest=test, summary=summary,
                        expected_total_pairs=COUNTS["test"], expected_train_pairs=0,
                        expected_dev_pairs=0, expected_test_pairs=COUNTS["test"]),
        run=replace(old.run, input_jsonl=test, output_dir=root / "test-only",
                    num_shards=4, minimum_free_gib=12, maximum_output_gib=12))


def check_history(old, summary):
    require(summary["complete"] is True and summary["missing_shards"] == []
            and summary["missing_pair_count"] == 0 and summary["release_order"] == "input_manifest"
            and summary["total_pairs"] == COUNTS["train"] + COUNTS["dev"]
            and summary["accepted_pairs"] == sum(ACCEPTED.values())
            and summary["test"]["total"] == 0, "Incomplete or wrong original release")
    for split, count in ACCEPTED.items():
        require(summary[split]["accepted"] == count and summary[split]["total"] == COUNTS[split],
                f"Wrong {split} counts")
    saved = read(old.run.output_dir / "provenance.json")
    actual = external.run_identity(old)
    actual["initial_performance"] = {"kokoro_worker_count": old.tts.worker_count}
    require(saved == summary["provenance"] == actual, "Original runtime, settings or input mismatch")
    runs = summary["invocations"]
    require({r["shard"] for r in runs if r["success"]} == set(range(old.run.num_shards))
            and all(r["kokoro_worker_count"] == old.tts.worker_count
                    and r["asr_batch_size"] == old.asr.batch_size
                    and r["gpu"] == "NVIDIA L4" for r in runs), "Original execution settings mismatch")


def distribution(rows):
    def stats(values):
        if not values:
            return {"n": 0}
        return dict(n=len(values), mean=float(np.mean(values)),
                    **dict(zip(("min", "p10", "median", "p90", "max"),
                               np.quantile(values, [0, .1, .5, .9, 1]).tolist())))

    result = {"pairs": len(rows), "length_bins": dict(Counter(str(r["length_bin"]) for r in rows)),
              "ja_chars": stats([len(r["ja_text"]) for r in rows]),
              "en_words": stats([len(r["en_text"].split()) for r in rows])}
    for lang, metric in (("ja", "cer"), ("en", "wer")):
        attempts = [a for r in rows for a in r["attempts"][lang] if a["generation_status"] == "ok"]
        result[lang + "_hours"] = sum(a["duration"] for a in attempts) / 3600
        result[metric] = stats([a[metric] for a in attempts if metric in a])
    return result


def update_identity(hashes, row, first):
    """Stream alignment-transfer-s2ut's sorted, compact JSON array digest."""
    text = {k: row[k] for k in ("pair_id", "split", "ja_text", "en_text")}
    for name, h in hashes.items():
        fields = text.copy()
        if name == "speech_manifest_hash":
            for lang in LANGS:
                fields[lang + "_audio"] = row[lang + "_wav_16k"]
                fields[lang + "_sha256"] = row[lang + "_sha256"]
        if not first:
            h.update(b",")
        h.update(json.dumps(fields, ensure_ascii=False, separators=(",", ":"),
                            sort_keys=True, allow_nan=False).encode())


def inspect_release(config, summary, metrics, audio_pairs, *, legacy):
    root = config.run.output_dir
    folder = root / RELEASE
    inventory = set()
    for i in range(config.run.num_shards):
        name = runner._shard_name(i, config.run.num_shards)
        inventory.update(_wav_inventory(root, name))
        if i % 8 == 0:
            print(f"[inventory] {i+1}/{config.run.num_shards}", flush=True)
    hashes = {s: sha256() for s in ("all", "accepted", "train", "dev", "test")}
    identities = {s: {k: sha256(b"[") for k in ("text_manifest_hash", "speech_manifest_hash")}
                  for s in COUNTS}
    comparison = []
    counts = Counter()
    with (folder / "all.jsonl").open("rb") as stream:
        for n, pair in enumerate(index_for_config(config).iter_rows(), 1):
            line = stream.readline()
            row = json.loads(line)
            validate_records(config, [pair], [row], summary["provenance"],
                             complete=True, audio_inventory=inventory)
            split = pair["split"]
            name = runner._shard_name(stable_shard(pair["pair_id"], config.run.num_shards),
                                      config.run.num_shards)
            for lang in LANGS:
                a, = row["attempts"][lang]
                path = runner._paths(config, name, pair["pair_id"], lang, 0)[1]
                require(Path(a["wav_16k"]) == path and path.is_absolute(), f"Wrong WAV path: {path}")
                metric, limit = ("cer", config.qc.max_ja_cer) if lang == "ja" else ("wer", config.qc.max_en_wer)
                passed = (a["generation_status"] == "ok" and
                          config.qc.min_duration_seconds <= a["duration"] <= config.qc.max_duration_seconds
                          and a.get(metric, float("inf")) <= limit)
                require(a["qc_pass"] == passed, f"Inconsistent QC at {pair['pair_id']}")
            metrics.add(row)
            hashes["all"].update(line)
            if split in ("dev", "test"):
                comparison.append(row)
            if row["qc_status"] == "accepted":
                key = (row["ja_sha256"], row["en_sha256"])
                require(audio_pairs.setdefault(key, split) == split, "Cross-split audio pair overlap")
                hashes[split].update(line)
                hashes["accepted"].update(line)
                update_identity(identities[split], row, counts[split] == 0)
                counts[split] += 1
            if n % 25000 == 0:
                print(f"[release] {n:,} checked", flush=True)
        require(not stream.read(1), "Unexpected extra release rows")
    digests = {s + ".jsonl": h.hexdigest() for s, h in hashes.items()}
    for name, digest in digests.items():
        if name != "all.jsonl":
            require(sha256_file(folder / name) == digest, f"Inconsistent {name}")
    digests["summary.json"] = sha256_file(folder / "summary.json")
    if legacy:
        require(digests == FROZEN, "Frozen release SHA256 mismatch")
    split_hashes = {}
    for split, values in identities.items():
        require(counts[split] == summary[split]["accepted"], f"Wrong accepted count for {split}")
        if summary[split]["total"]:
            split_hashes[split] = {}
            for key, h in values.items():
                h.update(b"]")
                split_hashes[split][key] = h.hexdigest()
    passed = [r for r in comparison if r["qc_status"] == "accepted"]
    return digests, split_hashes, dict(before=distribution(comparison), after=distribution(passed),
                                       acceptance_rate=len(passed) / len(comparison))


def publish(folder, sources, hashes, summary):
    """Preserve the two ordered byte streams and publish the marker last."""
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "summary.json"
    require(not marker.exists(), "Refusing to replace a completed migration")
    output = {}
    for name in hashes[0]:
        if name == "summary.json":
            continue
        print(f"[publish] {name}", flush=True)
        tmp = folder / (name + ".tmp")
        joined = sha256()
        with tmp.open("wb") as dest:
            for source, expected in zip(sources, hashes, strict=True):
                actual = sha256()
                with (source / name).open("rb") as src:
                    for block in iter(lambda: src.read(1024 * 1024), b""):
                        actual.update(block)
                        joined.update(block)
                        dest.write(block)
                require(actual.hexdigest() == expected[name], f"Source changed: {name}")
            dest.flush()
            os.fsync(dest.fileno())
        output[name] = joined.hexdigest()
        if name in ("train.jsonl", "dev.jsonl", "test.jsonl"):
            require(output[name] == hashes[int(name == "test.jsonl")][name], f"Split changed: {name}")
        tmp.replace(folder / name)
        require(sha256_file(folder / name) == output[name], f"Published bytes differ: {name}")
    summary["release_sha256"] = output
    external.write_json(marker, summary)


def migrate(drive):
    external.reset_external_cache()
    reset_indexes()
    project = drive / "ja-en-direct-s2st-corpus"
    config_path = project / "kokoro-jparacrawl-l4-config.yaml"
    old = load_config(config_path)
    require(old.run.output_dir == project / "kokoro-jparacrawl-l4" and old.run.resume
            and old.tts.backend == "kokoro", "Expected the saved L4 production configuration")
    legacy = old.run.output_dir / RELEASE
    require(sha256_file(legacy / "summary.json") == FROZEN["summary.json"], "Wrong old summary")
    previous = read(legacy / "summary.json")
    check_history(old, previous)
    upstream = drive / "jparacrawl-filtering/outputs/text-corpus-v2"
    manifest = upstream / "manifest.jsonl"
    root = project / "migration-add-test"
    require(root.resolve() == project.resolve() / root.name, "Redirected migration root")
    for sub in ("test-only", "manifests", "manifests/releases", "test-input-summary.json"):
        require((root / sub).resolve() == root.resolve() / sub, "Redirected migration output")
    combined = replace(old,
        run=replace(old.run, input_jsonl=manifest, output_dir=root),
        prepare=replace(old.prepare, manifest=manifest, summary=upstream / "summary.json",
                        expected_total_pairs=sum(COUNTS.values()), expected_test_pairs=COUNTS["test"]))
    print("[validate] Checking the upstream append and split isolation", flush=True)
    full, test_sha = check_inputs(old, combined)
    marker = root / RELEASE / "summary.json"
    if marker.exists():
        saved = read(marker)
        require(saved["complete"] is True and saved["provenance"]["input"] == full
                and saved["migration"]["legacy_sha256"] == FROZEN
                and set(saved["release_sha256"]) == set(FROZEN) - {"summary.json"}
                and all(sha256_file(marker.parent / k) == v for k, v in saved["release_sha256"].items()),
                "Existing migration differs. No files replaced.")
        print("[done] Verified existing migration", marker)
        return saved
    test = test_profile(old, root, upstream / "test.jsonl", test_sha)
    require(external.validate_external(test)["manifest_sha256"] == test_sha, "Test input changed")
    identity = external.run_identity(test)
    for key, value in identity.items():
        if key not in ("input", "run_input_sha256", "num_shards"):
            require(previous["provenance"][key] == value, f"Test runtime mismatch: {key}")
    history_files = [config_path, old.run.output_dir / "provenance.json", *(legacy / k for k in FROZEN)]
    snapshot = {p: file_stamp(p) for p in history_files}
    metrics, audio_pairs = AttemptMetrics(), {}
    print("[validate] Checking original release, QC records and WAV inventory", flush=True)
    old_hash, ids, dev = inspect_release(old, previous, metrics, audio_pairs, legacy=True)
    for cfg in (old, combined, test):
        external.verify_inputs(cfg)
    require(all(file_stamp(p) == stamp for p, stamp in snapshot.items()), "Original files changed")
    print("[test] Original release verified. Running only test shards.", flush=True)
    for i in range(test.run.num_shards):
        shard = runner._shard_name(i, test.run.num_shards)
        if not (test.run.output_dir / "manifests/qc" / (shard + ".jsonl")).is_file():
            runner.run_shard(test, i)
    extra = runner.consolidate(test, audio_verification="full")
    require(extra["complete"] and extra["total_pairs"] == extra["test"]["total"] == COUNTS["test"],
            "Incomplete test release")
    test_hash, test_ids, comparison = inspect_release(test, extra, metrics, audio_pairs, legacy=False)
    for cfg in (old, combined, test):
        external.verify_inputs(cfg)
    require(all(file_stamp(p) == stamp for p, stamp in snapshot.items()), "Original files changed")

    # Counts and hours are disjoint. Recompute aggregate attempt metrics from
    # every record, including failed generations and rejected pairs.
    total = sum(COUNTS.values())
    accepted = previous["accepted_pairs"] + extra["accepted_pairs"]
    summary = dict(complete=True, release_order="input_manifest", missing_shards=[], missing_pair_count=0,
                   total_pairs=total, accepted_pairs=accepted, rejected_pairs=total - accepted,
                   acceptance_rate=accepted / total, accepted_by_corpus={full["corpus"]: accepted},
                   train=previous["train"], dev=previous["dev"], test=extra["test"], **metrics.result())
    for lang in LANGS:
        hours = f"{lang}_hours"
        for split in COUNTS:
            summary[f"{split}_{hours}"] = summary[split][hours]
        summary[hours] = sum(summary[s][hours] for s in COUNTS)
    summary["provenance"] = dict(input=full, train_dev=previous["provenance"], test=extra["provenance"])
    summary["audio_verification"] = {"train_dev": "inventory", "test": "full"}
    summary["migration"] = dict(legacy_release=str(legacy), legacy_sha256=old_hash,
                                test_release=str(test.run.output_dir / RELEASE), test_sha256=test_hash,
                                test_input_sha256=test_sha, saved_config_sha256=sha256_file(config_path),
                                train_dev_byte_identical=True, cross_split_overlap=0,
                                speech_path_basis="absolute *_wav_16k as *_audio",
                                legacy_split_hashes=ids, new_split_hashes={**ids, **test_ids})
    summary["dev_test_comparison"] = {"dev": dev, "test": comparison}
    publish(marker.parent, [legacy, test.run.output_dir / RELEASE], [old_hash, test_hash], summary)
    print("[done]", marker, flush=True)
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add-test", action="store_true", required=True)
    parser.parse_args()
    migrate(Path("/content/drive/MyDrive"))
