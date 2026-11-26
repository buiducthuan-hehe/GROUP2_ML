import numpy as np
import pandas as pd
import pytest

from Lab3.scripts.cluster_handoff import export_labels
from Lab3.scripts.check_role_e import check_project
from Lab3.scripts.final_report import build_final_report
from Lab3.main import main


def test_export_real_labels_and_align(tmp_path):
    p = export_labels([3, 1, 2], [1, 0, 0], "kmeans", tmp_path)
    df = pd.read_csv(p)
    assert df.customer_id.tolist() == [3, 1, 2]
    assert df.cluster.tolist() == [1, 0, 0]


def test_export_rejects_duplicate_ids(tmp_path):
    with pytest.raises(ValueError, match="unique"):
        export_labels([1, 1], [0, 1], "kmeans", tmp_path)


def test_export_rejects_bad_dbscan_noise(tmp_path):
    with pytest.raises(ValueError, match="-1"):
        export_labels([1, 2], [-2, 0], "dbscan", tmp_path)


def test_preflight_detects_empty_and_missing(tmp_path):
    path = tmp_path / 'model/algorithms/kmeans.py'
    path.parent.mkdir(parents=True)
    path.touch()
    results = check_project(tmp_path)
    assert next(s for name,s,_ in results if name == 'B: K-Means') == 'EMPTY'
    assert next(s for name,s,_ in results if name == 'A: cleaned dataset') == 'MISSING'


def test_full_report_marks_unknown_params(tmp_path):
    customers = pd.DataFrame({'customer_id':[1,2,3,4], 'age':[20,21,50,52],
                              'annual_income':[20,21,70,71], 'spending_score':[15,16,85,86]})
    comparison = pd.DataFrame({'model':['kmeans'], 'n_clusters':[2], 'silhouette':[0.78]})
    profile = {'kmeans': pd.DataFrame({'cluster':[0,1], 'customer_count':[2,2]})}
    p=build_final_report(customers,comparison,profile,tmp_path,tmp_path/'imgs','StandardScaler')
    txt=p.read_text(encoding='utf8')
    assert '0.78' in txt and 'Chưa có ảnh kết quả' in txt and 'Cần bổ sung' in txt


def test_strict_main_requires_scaled_and_all(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(['--data',str(tmp_path/'none.csv'), '--require-scaled'])
    assert exc.value.code == 2
