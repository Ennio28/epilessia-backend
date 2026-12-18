import sqlite3

import pytest

from app import config, db


def fake_result(pre=(0.5, 0.9), ict=(None, 1.0)):
    return {
        "preictal": {"sensitivity": pre[0], "specificity": pre[1]},
        "ictal": {"sensitivity": ict[0], "specificity": ict[1]},
        "timeline": {"bins": 2, "true": [0, 1], "pred": [0, 2]},
    }


def save(**kw):
    args = dict(action="train", dataset="synthetic", network="cnn", balance=True,
                specification="none", classification="point", result=fake_result(), epochs=5)
    args.update(kw)
    return db.save_run(**args)


def test_database_file_is_created_on_first_use():
    assert not config.DB_PATH.exists()
    save()
    assert config.DB_PATH.exists()


def test_save_and_get_roundtrip_preserves_json_and_types():
    run_id = save(history=[{"epoch": 1, "train_loss": 0.5, "val_loss": None}], duration_s=1.5)
    run = db.get_run(run_id)
    assert run["id"] == run_id and run["action"] == "train"
    assert run["balance"] is True
    assert run["result"]["timeline"]["pred"] == [0, 2]
    assert run["history"][0]["val_loss"] is None
    assert run["duration_s"] == 1.5
    assert run["pre_sensitivity"] == 0.5 and run["ict_sensitivity"] is None


def test_list_is_newest_first_filterable_and_light():
    a = save(dataset="A")
    b = save(dataset="B")
    c = save(dataset="A", action="test")
    assert [r["id"] for r in db.list_runs()] == [c, b, a]
    assert [r["id"] for r in db.list_runs("A")] == [c, a]
    assert "result" not in db.list_runs()[0]  # il JSON pesante non e' nell'elenco
    assert len(db.list_runs(limit=2)) == 2


@pytest.mark.parametrize("limit, expected", [(0, 1), (-5, 1), (10_000, 3)])
def test_limit_is_clamped(limit, expected):
    for _ in range(3):
        save()
    assert len(db.list_runs(limit=limit)) == expected


def test_delete_and_clear():
    a = save(dataset="A")
    save(dataset="B")
    save(dataset="B")
    assert db.delete_run(a) is True
    assert db.delete_run(a) is False
    assert db.get_run(a) is None
    assert db.clear_runs("B") == 2
    assert db.list_runs() == []
    save()
    save()
    assert db.clear_runs() == 2


def test_invalid_action_is_rejected_by_the_schema():
    with pytest.raises(sqlite3.IntegrityError):
        save(action="explode")


def test_sql_injection_in_filters_is_inert():
    save(dataset="A")
    assert db.list_runs("A' OR '1'='1") == []
    assert len(db.list_runs()) == 1


def test_data_survives_reopening_the_connection():
    run_id = save()
    assert db.get_run(run_id) is not None  # nuova connessione: i dati sono su disco
