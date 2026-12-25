"""데이터 인터페이스: Protocol 충족, Parquet 자리표시 로더의 오류·버전 필터."""

import pandas as pd
import pytest

from hamo.recommend.data import (DataContractError, DataSource, DataUnavailableError, FixtureDataSource,
                                 ParquetDataSource)
from hamo.contracts import validate_frame

CFG = {"processed_dir": "processed", "dataset": "lb", "catalog_file": "catalog.parquet",
       "prior_file": "artist_prior.parquet", "prior_version_prefix": "full_all_labeled_",
       "profiles_file": "profiles.parquet", "tag_dir": "w3", "tag_vectors_file": "artist_tag_vectors.parquet",
       "tag_vocab_file": "tag_vocab.parquet", "known_items_file": "user_known_items.parquet"}


def test_fixture_satisfies_protocol_and_contract():
    fx = FixtureDataSource()
    assert isinstance(fx, DataSource)
    assert validate_frame(fx.catalog(), "catalog").ok
    assert validate_frame(fx.artist_prior(), "artist_prior").ok
    assert fx.profile("u_sparse") is None


def test_parquet_missing_file_is_explicit(tmp_path):
    ds = ParquetDataSource(tmp_path, CFG)
    assert isinstance(ds, DataSource)
    with pytest.raises(DataUnavailableError, match="W3 catalog"):
        ds.catalog()
    assert ds.tag_space() is None          # 태그 벡터 없음 → P 전부 null (예외 아님)
    assert ds.profile("u") is None


def test_parquet_filters_prior_version_and_loads(tmp_path):
    d = tmp_path / "processed" / "lb"
    d.mkdir(parents=True)
    fx = FixtureDataSource()
    fx.catalog().to_parquet(d / "catalog.parquet")
    pri = fx.artist_prior()
    other = pri.assign(version="eval_train_users_x", S_a=0.5)
    pd.concat([pri, other]).to_parquet(d / "artist_prior.parquet")
    ds = ParquetDataSource(tmp_path, CFG)
    assert len(ds.catalog()) == 48 and ds.data_version.startswith("lb:catalog=")
    assert set(ds.artist_prior()["version"]) == {"full_all_labeled_fixture"}
    assert ds.global_mu() == pytest.approx(0.093)

    ts = fx.tag_space()           # W3 long 형식으로 써 보고 다시 읽어 같은 벡터인지 확인
    w3 = tmp_path / "processed" / "w3"
    w3.mkdir()
    long = [(a, ts.vocab[i], float(v[i]), ts.version) for a, v in ts.artist_vecs.items() for i in range(len(v)) if v[i] > 0]
    pd.DataFrame(long, columns=["artist_key", "tag", "weight", "version"]).to_parquet(w3 / "artist_tag_vectors.parquet")
    pd.DataFrame({"tag": ts.vocab, "df": 1, "idf": 1.0}).to_parquet(w3 / "tag_vocab.parquet")
    back = ParquetDataSource(tmp_path, CFG).tag_space()
    assert back.version == ts.version and back.vocab == ts.vocab
    assert set(back.artist_vecs) == set(ts.artist_vecs)
    assert all((back.artist_vecs[a] == ts.artist_vecs[a]).all() for a in ts.artist_vecs)


def test_parquet_rejects_missing_columns(tmp_path):
    d = tmp_path / "processed" / "lb"
    d.mkdir(parents=True)
    FixtureDataSource().catalog().drop(columns=["duration_sec"]).to_parquet(d / "catalog.parquet")
    with pytest.raises(DataContractError, match="duration_sec"):
        ParquetDataSource(tmp_path, CFG).catalog()
