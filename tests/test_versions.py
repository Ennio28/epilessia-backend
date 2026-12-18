"""Versioni delle reti: archiviazione, promozione, sidecar, cache, attribuzione dei run."""
import os
import threading

import pytest
import torch

from app import pipeline, versions
from app.models import build_model

DS, KIND = "ds1", "multilayer"


def ckpt(trained_at="2026-12-18T11:03:16+00:00", **meta):
    model = build_model(KIND, n_in=29)
    return {"state": model.state_dict(), "bias": [0.0] * 3,
            "meta": {"dataset": DS, "kind": KIND, "trained_at": trained_at, **meta}}


def archived():
    folder = versions.archive_dir(DS, KIND)
    return sorted(p.name for p in folder.glob("*.pt")) if folder.exists() else []


def test_version_is_derived_from_trained_at_in_utc():
    assert versions.version_from_meta("2026-12-18T11:03:16+00:00") == "20261218T110316Z"
    assert versions.version_from_meta("2026-12-18T12:03:16+01:00") == "20261218T110316Z"
    assert versions.version_from_meta("2026-12-18T11:03:16") == "20261218T110316Z"  # senza fuso: UTC
    assert versions.version_from_meta(None, 0) == "19700101T000000Z"                 # ripiego: mtime
    assert versions.version_from_meta("boh", 0) == "19700101T000000Z"
    assert versions.valid_version("20261218T110316Z") and versions.valid_version("20261218T110316Z-12")
    for bad in ("../x", "20261218T110316", "20261218T110316Z-", "abc", "20261218T110316Z/..", ""):
        assert not versions.valid_version(bad)


def test_first_save_has_no_archive_and_writes_version_in_meta():
    v = versions.write_current(DS, KIND, ckpt())
    assert v == "20261218T110316Z"
    assert archived() == []
    assert versions.describe_file(pipeline.model_path(DS, KIND))["meta"]["version"] == v
    assert [(r.version, r.current) for r in versions.list_versions(DS, KIND)] == [(v, True)]


def test_overwrite_archives_the_previous_current():
    old = versions.write_current(DS, KIND, ckpt("2026-12-18T11:00:00+00:00"))
    old_bytes = pipeline.model_path(DS, KIND).read_bytes()
    new = versions.write_current(DS, KIND, ckpt("2026-12-18T12:00:00+00:00"))
    assert (old, new) == ("20261218T110000Z", "20261218T120000Z")
    assert archived() == [f"{old}.pt"]
    assert versions.archive_path(DS, KIND, old).read_bytes() == old_bytes
    assert versions.describe_file(pipeline.model_path(DS, KIND))["version"] == new
    assert [(r.version, r.current) for r in versions.list_versions(DS, KIND)] == [(new, True), (old, False)]
    assert not list(pipeline.model_path(DS, KIND).parent.rglob("*.tmp-*"))


def test_archive_falls_back_to_copy_when_hard_links_are_not_available(monkeypatch):
    def no_link(*a, **k):
        raise OSError("no hard links")
    versions.write_current(DS, KIND, ckpt("2026-12-18T11:00:00+00:00"))
    monkeypatch.setattr(os, "link", no_link)
    versions.write_current(DS, KIND, ckpt("2026-12-18T12:00:00+00:00"))
    assert archived() == ["20261218T110000Z.pt"]
    assert versions.describe_file(versions.archive_path(DS, KIND, "20261218T110000Z"))["version"] == "20261218T110000Z"


def test_same_second_gets_a_suffix_and_stays_ordered():
    got = [versions.write_current(DS, KIND, ckpt()) for _ in range(11)]
    assert got[:3] == ["20261218T110316Z", "20261218T110316Z-2", "20261218T110316Z-3"] and got[-1].endswith("-11")
    listed = [r.version for r in versions.list_versions(DS, KIND)]
    assert listed[0] == got[-1] and listed[1] == got[-2] and listed[-1] == got[0]  # -11 prima di -10, -2, base
    for r in versions.list_versions(DS, KIND):
        assert versions.describe_file(r.path)["meta"]["version"] == r.version


def test_failed_save_keeps_the_current_and_leaves_no_temporaries(monkeypatch):
    v = versions.write_current(DS, KIND, ckpt("2026-12-18T11:00:00+00:00"))
    path = pipeline.model_path(DS, KIND)
    before = path.read_bytes()

    def broken_save(obj, f, *a, **k):
        with open(f, "wb") as fh:
            fh.write(b"mezzo file")
        raise RuntimeError("disco pieno")
    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(RuntimeError, match="disco pieno"):
        versions.write_current(DS, KIND, ckpt("2026-12-18T12:00:00+00:00"))
    assert path.read_bytes() == before and archived() == []
    assert not list(path.parent.rglob("*.tmp-*"))
    assert [r.version for r in versions.list_versions(DS, KIND)] == [v]


def test_legacy_file_gets_a_derived_version_without_being_rewritten():
    path = pipeline.model_path(DS, KIND)
    path.parent.mkdir(parents=True)
    torch.save(ckpt("2026-01-01T00:00:00+00:00"), path)
    before, mtime = path.read_bytes(), path.stat().st_mtime_ns
    info = pipeline.describe_model(DS, KIND)
    assert info["version"] == "20260101T000000Z" and info["current"] is True
    assert info["meta"]["version"] == info["version"]
    assert path.read_bytes() == before and path.stat().st_mtime_ns == mtime
    # sovrascrivendo, la vecchia viene archiviata col nome derivato e il file resta identico
    versions.write_current(DS, KIND, ckpt("2026-12-18T11:00:00+00:00"))
    assert versions.archive_path(DS, KIND, "20260101T000000Z").read_bytes() == before


def test_sidecar_follows_the_version_across_archive_and_promotion():
    a = versions.write_current(DS, KIND, ckpt("2026-12-18T11:00:00+00:00"))
    versions.update_sidecar(DS, KIND, a, {"label": "base", "notes": "prima prova"})
    b = versions.write_current(DS, KIND, ckpt("2026-12-18T12:00:00+00:00"))  # a viene archiviata
    assert versions.read_sidecar(DS, KIND, a) == {"label": "base", "notes": "prima prova"}
    assert versions.read_sidecar(DS, KIND, b) == {"label": None, "notes": None}
    assert versions.delete_version(DS, KIND, b) == {"promoted": a}  # a torna corrente
    assert versions.resolve(DS, KIND).version == a and versions.read_sidecar(DS, KIND, a)["label"] == "base"
    versions.update_sidecar(DS, KIND, a, {"label": ""})  # "" cancella solo il campo
    assert versions.read_sidecar(DS, KIND, a) == {"label": None, "notes": "prima prova"}
    versions.update_sidecar(DS, KIND, a, {"notes": None})
    assert not versions.sidecar_path(DS, KIND, a).exists()


def test_sidecar_of_another_version_or_corrupt_is_ignored():
    v = versions.write_current(DS, KIND, ckpt())
    path = versions.sidecar_path(DS, KIND, v)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"version": "20000101T000000Z", "label": "altra"}', encoding="utf-8")
    assert versions.read_sidecar(DS, KIND, v)["label"] is None
    path.write_text("{non json", encoding="utf-8")
    assert versions.read_sidecar(DS, KIND, v) == {"label": None, "notes": None}


def test_delete_current_promotes_most_recent_archived_and_cleans_up():
    v1 = versions.write_current(DS, KIND, ckpt("2026-12-18T10:00:00+00:00"))
    v2 = versions.write_current(DS, KIND, ckpt("2026-12-18T11:00:00+00:00"))
    v3 = versions.write_current(DS, KIND, ckpt("2026-12-18T12:00:00+00:00"))
    assert versions.delete_version(DS, KIND, "20200101T000000Z") is None
    assert versions.delete_version(DS, KIND, v3) == {"promoted": v2}
    assert [(r.version, r.current) for r in versions.list_versions(DS, KIND)] == [(v2, True), (v1, False)]
    assert versions.delete_version(DS, KIND, v1) == {"promoted": None}  # archiviata: la corrente non cambia
    assert versions.delete_version(DS, KIND, v2) == {"promoted": None}  # ultima rimasta: sparisce come oggi
    assert versions.list_versions(DS, KIND) == [] and not versions.archive_dir(DS, KIND).parent.exists()


def test_archive_equal_to_current_is_listed_once():
    v = versions.write_current(DS, KIND, ckpt())
    versions.archive_dir(DS, KIND).mkdir(parents=True, exist_ok=True)
    os.link(pipeline.model_path(DS, KIND), versions.archive_path(DS, KIND, v))  # avanzo di un salvataggio interrotto
    assert [(r.version, r.current) for r in versions.list_versions(DS, KIND)] == [(v, True)]


def test_describe_is_cached_by_file_identity(monkeypatch):
    calls = []
    real = versions.load_checkpoint
    monkeypatch.setattr(versions, "load_checkpoint", lambda raw: calls.append(1) or real(raw))
    versions.write_current(DS, KIND, ckpt("2026-12-18T11:00:00+00:00"))
    for _ in range(3):
        pipeline.describe_model(DS, KIND)
    assert len(calls) == 1
    versions.write_current(DS, KIND, ckpt("2026-12-18T12:00:00+00:00"))  # nuovo file: nuova voce
    assert pipeline.describe_model(DS, KIND)["version"] == "20261218T120000Z" and len(calls) == 2
    versions.clear_cache()
    pipeline.describe_model(DS, KIND)
    assert len(calls) == 3
    info = pipeline.describe_model(DS, KIND)
    info["meta"]["epochs"] = 999  # chi riceve il dict non altera la cache
    assert pipeline.describe_model(DS, KIND)["meta"].get("epochs") != 999


def test_describe_while_writing_never_fails():
    versions.write_current(DS, KIND, ckpt("2026-12-18T10:00:00+00:00"))
    errors, stop = [], threading.Event()

    def reader():
        while not stop.is_set():
            try:
                info = pipeline.describe_model(DS, KIND)
                assert info is not None and info["current"] and info["layers"]
                versions.list_versions(DS, KIND)
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
                return

    t = threading.Thread(target=reader)
    t.start()
    try:
        for i in range(15):
            versions.write_current(DS, KIND, ckpt(f"2026-12-18T11:00:{i:02d}+00:00"))
    finally:
        stop.set()
        t.join()
    assert errors == [] and len(versions.list_versions(DS, KIND)) == 16


def test_cleanup_tmp_removes_leftovers_only():
    versions.write_current(DS, KIND, ckpt())
    folder = pipeline.model_path(DS, KIND).parent
    versions.archive_dir(DS, KIND).mkdir(parents=True, exist_ok=True)
    junk = [folder / "multilayer.pt.tmp-abcd1234", versions.archive_dir(DS, KIND) / "x.json.tmp-9"]
    for p in junk:
        p.write_bytes(b"x")
    assert versions.cleanup_tmp() == 2
    assert not any(p.exists() for p in junk) and pipeline.model_path(DS, KIND).exists()


def test_versions_folder_is_not_a_dataset():
    versions.write_current(DS, KIND, ckpt("2026-12-18T11:00:00+00:00"))
    versions.write_current(DS, KIND, ckpt("2026-12-18T12:00:00+00:00"))
    assert pipeline.saved_datasets() == [DS]


# ------------------------------------------------- attribuzione dei run
def run(id, action, created_at, model_version=None):
    return {"id": id, "action": action, "created_at": created_at, "model_version": model_version}


def test_attribute_runs_exact_and_estimated():
    vs = [("B", "2026-12-18T12:00:00+00:00"), ("A", "2026-12-18T10:00:00+00:00")]  # ordine qualsiasi
    runs = [  # dalla piu' recente
        run(9, "test", "2026-12-18T13:00:00+00:00", "A"),                  # esatto: test su una vecchia
        run(8, "test", "2026-12-18T12:30:00+00:00"),                       # stima: B
        run(7, "train", "2026-12-18T12:01:00+00:00"),                      # stima: B
        run(6, "test", "2026-12-18T11:00:00+00:00"),                       # stima: A
        run(5, "train", "2026-12-18T10:05:00+00:00"),                      # stima: A
        run(4, "train", "2026-12-18T09:00:00+00:00"),                      # prima della versione piu' vecchia
        run(3, "test", "2026-12-18T09:30:00+00:00", "gone"),               # versione cancellata
    ]
    got = {v: {a: (r or {}).get("id") for a, r in d.items()} for v, d in versions.attribute_runs(runs, vs).items()}
    assert got == {"A": {"train": 5, "test": 9}, "B": {"train": 7, "test": 8}}


def test_attribute_runs_exact_beats_estimate_and_missing_results_are_none():
    vs = [("A", "2026-12-18T10:00:00+00:00"), ("B", "2026-12-18T12:00:00+00:00")]
    runs = [run(2, "train", "2026-12-18T12:05:00+00:00", "B"), run(1, "train", "2026-12-18T10:05:00+00:00")]
    got = versions.attribute_runs(runs, vs)
    assert got["A"]["train"]["id"] == 1 and got["B"]["train"]["id"] == 2
    assert got["A"]["test"] is None and versions.attribute_runs([], vs)["B"] == {"train": None, "test": None}
