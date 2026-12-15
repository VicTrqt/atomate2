import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

logger = logging.getLogger("atomate2")


def test_run_silicon_carbide_shg(
    mock_abinit: Callable,
    mock_mrgddb: Callable,
    mock_anaddb: Callable,
    abinit_test_dir: Path,
    clean_dir: Path,
) -> None:
    """
    Test the ShgFlowMaker for silicon carbide second-harmonic generation (SHG).

    This test verifies that the SHG flow maker correctly executes all necessary
    DFPT calculations including SCF, DDK, DDE, DTE perturbations, DDB merging,
    and ANADDB post-processing.

    Parameters
    ----------
    mock_abinit
        Fixture to mock ABINIT runs.
    mock_mrgddb
        Fixture to mock mrgddb runs.
    mock_anaddb
        Fixture to mock anaddb runs.
    abinit_test_dir
        Path to the ABINIT test directory.
    clean_dir
        Fixture to provide a clean working directory.
    """
    from jobflow import run_locally
    from monty.serialization import loadfn
    from pymatgen.core.structure import Structure

    from atomate2.abinit.schemas.anaddb import AnaddbTaskDoc

    # Load the initial structure, maker, and reference paths from test directory
    test_dir = (
        abinit_test_dir / "flows" / "dfpt_core" / "ShgFlowMaker" / "silicon_carbide_shg"
    )
    structure = Structure.from_file(test_dir / "initial_structure.json.gz")
    maker_info = loadfn(test_dir / "maker.json.gz")
    maker = maker_info["maker"]
    ref_paths = loadfn(test_dir / "ref_paths.json.gz")

    # Setup mock fixtures with reference paths
    mock_abinit(ref_paths)
    mock_mrgddb(ref_paths)
    mock_anaddb(ref_paths)

    # Create and run the flow locally, ensuring successful completion
    flow_or_job = maker.make(structure)
    responses = run_locally(
        flow_or_job, create_folders=True, ensure_success=True, raise_immediately=True
    )

    # Validate the number of jobs executed
    # Expected: 1 SCF + 3 DDK + 1 generate_perts + 3 DDE + 4 DTE + 1 mrgddb + 1 anaddb
    assert len(responses) == 14

    # Verify each job in the flow
    for job, _ in flow_or_job.iterflow():
        if job.name == "generate_perts":
            # List of 2 objects: the first is the flow that replaces the job
            # and the second is the output associated to the flow
            assert len(responses[job.uuid]) == 2
            continue
        assert len(responses[job.uuid]) == 1
        if job.name == "Anaddb":
            output1 = responses[job.uuid][1].output
            assert isinstance(output1, AnaddbTaskDoc)
            # No phonon perturbations: anaddb did not compute the BECs
            assert output1.output.born is None


def test_run_silicon_carbide_shg_scissor_combined(
    mock_abinit: Callable,
    mock_mrgddb: Callable,
    mock_anaddb: Callable,
    abinit_test_dir: Path,
    clean_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Test the combined no-scissor/with-scissor SHG flow end to end with mocked outputs.

    This test runs the flow built by ``ShgFlowMaker.with_scissor_combined``
    locally with mocked ABINIT/MrgDdb/Anaddb runs. A scissor of 0.0 is used so
    that the scissored branch is physically identical to the no-scissor one and
    its reference outputs can be shared; the scissored-branch reference inputs
    (with ``dfpt_sciss`` and the 1WF warm-start wiring) were recorded from the
    flow itself. The mock input checks therefore verify that the scissored DDE
    jobs carry ``dfpt_sciss`` and read the 1WF files of the no-scissor DDE jobs,
    and that the two branches keep separate MrgDdb/Anaddb chains.

    Parameters
    ----------
    mock_abinit
        Fixture to mock ABINIT runs.
    mock_mrgddb
        Fixture to mock mrgddb runs.
    mock_anaddb
        Fixture to mock anaddb runs.
    abinit_test_dir
        Path to the ABINIT test directory.
    clean_dir
        Fixture to provide a clean working directory.
    monkeypatch
        Fixture to patch the abipy abiget helper used at flow-construction
        time with the recorded reference result.
    """
    from abipy.abio.inputs import AbinitInput
    from jobflow import run_locally
    from monty.serialization import loadfn
    from pymatgen.core.structure import Structure

    from atomate2.abinit.schemas.anaddb import AnaddbTaskDoc
    from atomate2.utils.testing.abinit import load_abiget_result

    test_dir = (
        abinit_test_dir
        / "flows"
        / "dfpt_core"
        / "ShgFlowMaker"
        / "silicon_carbide_shg_scissor_combined"
    )
    structure = Structure.from_file(test_dir / "initial_structure.json.gz")
    maker_info = loadfn(test_dir / "maker.json.gz")
    maker = maker_info["maker"]
    ref_paths = loadfn(test_dir / "ref_paths.json.gz")

    # Replay the recorded DTE perturbations instead of running abiget: the
    # combined flow builds the DDE/DTE jobs at construction time, so there is
    # no generate_perts job in which the mock could replay them
    abiget_ref = loadfn(
        abinit_test_dir
        / "flows"
        / "dfpt_core"
        / "ShgFlowMaker"
        / "silicon_carbide_shg"
        / "generate_perts"
        / "1"
        / "abiget.json.gz"
    )
    dte_perts = load_abiget_result(
        "abiget_irred_dteperts", abiget_ref["abiget_irred_dteperts"]["default"]
    )
    monkeypatch.setattr(
        AbinitInput,
        "abiget_irred_dteperts",
        lambda _self, *_args, **_kwargs: dte_perts,
    )

    # Setup mock fixtures with reference paths
    mock_abinit(ref_paths)
    mock_mrgddb(ref_paths)
    mock_anaddb(ref_paths)

    # Create and run the flow locally, ensuring successful completion
    flow_or_job = maker.make(structure)
    responses = run_locally(
        flow_or_job, create_folders=True, ensure_success=True, raise_immediately=True
    )

    # Validate the number of jobs executed
    # Expected: 1 SCF + 3 DDK + 3 DDE + 3 scissored DDE + 4 DTE + 4 scissored
    # DTE + 1 mrgddb + 1 scissored mrgddb + 1 anaddb + 1 scissored anaddb
    assert len(responses) == 22

    # Verify each job in the flow and that both branches produced an Anaddb doc
    anaddb_outputs = []
    for job, _ in flow_or_job.iterflow():
        assert len(responses[job.uuid]) == 1
        if job.name.startswith("Anaddb"):
            output = responses[job.uuid][1].output
            assert isinstance(output, AnaddbTaskDoc)
            anaddb_outputs.append(output)
    assert len(anaddb_outputs) == 2


def test_shg_flow_maker_with_scissor_combined(
    abinit_test_dir: Path,
    clean_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Test the combined no-scissor/with-scissor SHG flow of ShgFlowMaker.

    This test builds the flow returned by
    ``ShgFlowMaker.with_scissor_combined`` and checks its structure without
    running ABINIT (the DTE perturbations are replayed from the recorded
    abiget reference data of the silicon carbide SHG test). It asserts that
    the SCF and DDK jobs are shared by both branches, that the scissored DDE
    jobs are warm-started from the no-scissor DDE ones through the 1WF
    (get1wf/ird1wf) dependency edge, that ``dfpt_sciss`` appears only in the
    scissored branch, and that the two branches keep separate DDE/DTE/MrgDdb/
    Anaddb chains so that the two DDBs are never merged.

    Parameters
    ----------
    abinit_test_dir
        Path to the ABINIT test directory.
    clean_dir
        Fixture to provide a clean working directory.
    monkeypatch
        Fixture to patch the abipy abiget helper used at flow-construction
        time with the recorded reference result.
    """
    import abipy.core.abinit_units as abu
    from abipy.abio.input_tags import DDE
    from abipy.abio.inputs import AbinitInput
    from jobflow import Flow
    from monty.serialization import loadfn
    from pymatgen.core.structure import Structure

    from atomate2.abinit.flows.dfpt_core import ShgFlowMaker
    from atomate2.abinit.jobs.core import StaticMaker
    from atomate2.abinit.sets.core import ShgStaticSetGenerator
    from atomate2.utils.testing.abinit import load_abiget_result

    test_dir = (
        abinit_test_dir / "flows" / "dfpt_core" / "ShgFlowMaker" / "silicon_carbide_shg"
    )
    structure = Structure.from_file(test_dir / "initial_structure.json.gz")

    # Replay the recorded DTE perturbations instead of running abiget
    abiget_ref = loadfn(test_dir / "generate_perts" / "1" / "abiget.json.gz")
    dte_perts = load_abiget_result(
        "abiget_irred_dteperts", abiget_ref["abiget_irred_dteperts"]["default"]
    )
    monkeypatch.setattr(
        AbinitInput,
        "abiget_irred_dteperts",
        lambda _self, *_args, **_kwargs: dte_perts,
    )

    # Same laptop-sized static setup as the recorded silicon carbide SHG test
    static_maker = StaticMaker(
        input_set_generator=ShgStaticSetGenerator(
            pseudos="ONCVPSP-LDA-SR-PDv0.4:standard",
            user_abinit_settings={
                "nstep": 500,
                "toldfe": 1e-4,
                "autoparal": 1,
                "npfft": 1,
            },
            factory_kwargs={
                "smearing": "nosmearing",
                "spin_mode": "unpolarized",
                "kppa": 10,
            },
        )
    )
    maker = replace(ShgFlowMaker.with_scissor_combined(1.0), static_maker=static_maker)
    assert maker.scissor == 1.0
    flow = maker.make(structure)
    assert isinstance(flow, Flow)

    jobs = [job for job, _ in flow.iterflow()]
    names = [job.name for job in jobs]

    # Shared jobs appear only once; each branch has its own DDE, DTE, MrgDdb
    # and Anaddb jobs
    assert names.count("Scf calculation") == 1
    assert sum(n.startswith("DDK calculation -") for n in names) == 3
    dde_jobs = [j for j in jobs if j.name.startswith("DDE calculation -")]
    sciss_dde_jobs = [j for j in jobs if j.name.startswith("DDE calculation (scissor)")]
    dte_jobs = [j for j in jobs if j.name.startswith("DTE calculation -")]
    sciss_dte_jobs = [j for j in jobs if j.name.startswith("DTE calculation (scissor)")]
    assert len(dde_jobs) == len(sciss_dde_jobs) == 3
    assert len(dte_jobs) == len(sciss_dte_jobs) == 4
    mrgddb_jobs = [j for j in jobs if j.name.startswith("Merge DDB")]
    anaddb_jobs = [j for j in jobs if j.name.startswith("Anaddb")]
    assert {j.name for j in mrgddb_jobs} == {"Merge DDB", "Merge DDB (scissor)"}
    assert {j.name for j in anaddb_jobs} == {"Anaddb", "Anaddb (scissor)"}
    assert len(jobs) == 22

    # dfpt_sciss is set only in the scissored DDE branch
    for job in jobs:
        generator = getattr(job.maker, "input_set_generator", None)
        settings = getattr(generator, "user_abinit_settings", None) or {}
        is_sciss_dde = job.name.startswith("DDE calculation (scissor)")
        assert ("dfpt_sciss" in settings) == is_sciss_dde, job.name
        if is_sciss_dde:
            assert settings["dfpt_sciss"] == pytest.approx(1.0 * abu.eV_Ha)

    # get1wf (RF restart) edge: the scissored DDE jobs depend on the
    # no-scissor DDE 1WF files only, through the DDE:1WF dependency
    dde_1wf_dep = f"{DDE}:1WF"
    for job in dde_jobs:
        assert dde_1wf_dep not in job.maker.input_set_generator.prev_outputs_deps
    dde_uuids = {job.name: job.uuid for job in dde_jobs}
    for job in sciss_dde_jobs:
        assert dde_1wf_dep in job.maker.input_set_generator.prev_outputs_deps
        # the scissored DDE of direction i reads the 1WF of the no-scissor
        # DDE of the same direction
        suffix = job.name.rsplit(" - ", maxsplit=1)[1]
        assert dde_uuids[f"DDE calculation - {suffix}"] in job.input_uuids

    # The two branches keep separate chains and the two DDBs are never merged:
    # each MrgDdb only sees the DDE/DTE jobs of its own branch, and each
    # Anaddb only sees the MrgDdb of its own branch
    branch_uuids = {
        "Merge DDB": {j.uuid for j in dde_jobs + dte_jobs},
        "Merge DDB (scissor)": {j.uuid for j in sciss_dde_jobs + sciss_dte_jobs},
    }
    for job in mrgddb_jobs:
        assert set(job.input_uuids) == branch_uuids[job.name]
    scf_uuid = next(j.uuid for j in jobs if j.name == "Scf calculation")
    for job in anaddb_jobs:
        mrgddb_name = job.name.replace("Anaddb", "Merge DDB")
        mrgddb_uuid = next(j.uuid for j in mrgddb_jobs if j.name == mrgddb_name)
        # the Anaddb job sees its branch's merged DDB and the SCF structure
        assert set(job.input_uuids) == {mrgddb_uuid, scf_uuid}
    for job in jobs:
        inputs = set(job.input_uuids)
        in_plain = inputs & branch_uuids["Merge DDB"]
        in_sciss = inputs & branch_uuids["Merge DDB (scissor)"]
        assert not (in_plain and in_sciss), f"job {job.name} depends on both branches"


def test_run_si_phonon_band_structure(
    mock_abinit: Callable,
    mock_mrgddb: Callable,
    mock_mrgdvdb: Callable,
    mock_anaddb: Callable,
    abinit_test_dir: Path,
    clean_dir: Path,
) -> None:
    """
    Test the PhononMaker for silicon phonon band structure calculation.

    This test verifies that the phonon flow maker correctly executes all necessary
    DFPT calculations including SCF, DDK, DDE, WFQ, phonon perturbations, DDB merging,
    POT file merging, and ANADDB post-processing for phonon bands and DOS.

    Parameters
    ----------
    mock_abinit
        Fixture to mock ABINIT runs.
    mock_mrgddb
        Fixture to mock mrgddb runs.
    mock_mrgdvdb
        Fixture to mock mrgdv runs.
    mock_anaddb
        Fixture to mock anaddb runs.
    abinit_test_dir
        Path to the ABINIT test directory.
    clean_dir
        Fixture to provide a clean working directory.
    """
    from jobflow import run_locally
    from monty.serialization import loadfn
    from pymatgen.core.structure import Structure

    from atomate2.abinit.schemas.anaddb import AnaddbTaskDoc

    # Load the initial structure, maker, and reference paths from test directory
    test_dir = (
        abinit_test_dir
        / "flows"
        / "dfpt_core"
        / "PhononMaker"
        / "Si_phonon_bandstructure"
    )
    structure = Structure.from_file(test_dir / "initial_structure.json.gz")
    maker_info = loadfn(test_dir / "maker.json.gz")
    maker = maker_info["maker"]
    ref_paths = loadfn(test_dir / "ref_paths.json.gz")

    # Setup mock fixtures with reference paths
    mock_abinit(ref_paths)
    mock_mrgddb(ref_paths)
    mock_mrgdvdb(ref_paths)
    mock_anaddb(ref_paths)

    # Create and run the flow locally, ensuring successful completion
    flow_or_job = maker.make(structure)
    responses = run_locally(
        flow_or_job, create_folders=True, ensure_success=True, raise_immediately=True
    )

    # Validate the number of jobs executed
    # Expected: 1 SCF + 3 DDK + 1 generate_perts + 1 DDE + 2 WFQ
    # + 4 phonons + 1 mrgddb + 1 mrgdv + 1 anaddb
    assert len(responses) == 15

    # Verify each job in the flow
    for job, _ in flow_or_job.iterflow():
        if job.name == "generate_perts":
            # List of 2 objects: the first is the flow that replaces the job
            # and the second is the output associated to the flow
            assert len(responses[job.uuid]) == 2
            continue
        assert len(responses[job.uuid]) == 1
        if job.name.startswith("Anaddb"):
            output1 = responses[job.uuid][1].output
            assert isinstance(output1, AnaddbTaskDoc)
            # DDE + Gamma phonons: BECs computed (~0 for Si), one per atom
            born = output1.output.born
            assert born is not None
            assert len(born) == len(output1.structure)
            assert np.allclose(born, 0, atol=1e-2)
