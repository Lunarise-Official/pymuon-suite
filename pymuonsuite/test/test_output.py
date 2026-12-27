"""Tests for MuAirss cluster reports."""

from argparse import Namespace

from ase import Atoms

import numpy as np

from pymuonsuite.io.output import write_cluster_report

from soprano.collection import AtomsCollection


def test_cluster_report_fractional_muon_position(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    high = Atoms("SiH", cell=[[2, 0, 0], [1, 4, 0], [0, 0, 8]], pbc=True)
    high.info["name"] = "high"
    low = high.copy()
    low.info["name"] = "low"
    low.set_scaled_positions([[0, 0, 0], [1.25, 0.5, -0.25]])
    groups = (np.array([1, 1]), [np.array([0, 1])])
    collections = {1: AtomsCollection([high, low])}
    clusters = {"Si": {"uep": (groups, collections, np.array([[1.0], [-2.0]]))}}
    params = {
        "name": "run",
        "clustering_method": "kmeans",
        "clustering_kmeans_k": 1,
        "clustering_save_min": False,
        "clustering_save_type": None,
    }
    args = Namespace(structures="Si.cell", parameter_file="params.yaml")

    write_cluster_report(args, params, clusters)

    report = (tmp_path / "run_clusters.txt").read_text()
    assert "Minimum energy structure: low" in report
    assert "Muon fractional coordinates: 0.250000 0.500000 0.750000" in report
    # Keep the machine-readable report in its existing Cartesian format.
    row = np.loadtxt(tmp_path / "run_Si_uep_clusters.dat")
    assert row.size == 8
    np.testing.assert_allclose(row[-3:], [3.0, 2.0, -2.0])
