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
) -> None:
    """
    Test the combined no-scissor/with-scissor SHG flow end to end with mocked outputs.

    This test runs the flow built by ``ShgScissorCombinedFlowMaker``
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
    """
    from jobflow import run_locally
    from monty.serialization import loadfn
    from pymatgen.core.structure import Structure

    from atomate2.abinit.schemas.anaddb import AnaddbTaskDoc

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

    # Setup mock fixtures with reference paths
    mock_abinit(ref_paths)
    mock_mrgddb(ref_paths)
    mock_anaddb(ref_paths)

    # Create and run the flow locally, ensuring successful completion
    flow_or_job = maker.make(structure)
    responses = run_locally(
        flow_or_job, create_folders=True, ensure_success=True, raise_immediately=True
    )

    # Validate the number of job responses
    # Expected: 1 SCF + 3 DDK + 2 generate_perts (2 responses each) + 3 DDE
    # + 3 scissored DDE + 4 DTE + 4 scissored DTE + 1 mrgddb + 1 scissored
    # mrgddb + 1 anaddb + 1 scissored anaddb
    assert len(responses) == 24

    # Verify each job in the flow and that both branches produced an Anaddb doc
    anaddb_outputs = []
    for job, _ in flow_or_job.iterflow():
        if job.name.startswith("generate_perts"):
            # List of 2 objects: the first is the flow that replaces the job
            # and the second is the output associated to the flow
            assert len(responses[job.uuid]) == 2
            continue
        assert len(responses[job.uuid]) == 1
        if job.name.startswith("Anaddb"):
            output = responses[job.uuid][1].output
            assert isinstance(output, AnaddbTaskDoc)
            anaddb_outputs.append(output)
    assert len(anaddb_outputs) == 2


def test_shg_flow_maker_with_scissor_combined(
    abinit_test_dir: Path,
    clean_dir: Path,
) -> None:
    """
    Test the structure of the combined no-scissor/with-scissor SHG flow.

    This test builds the flow built by ``ShgScissorCombinedFlowMaker``
    and checks its structure without running ABINIT. It asserts that the
    no-scissor branch is the usual ShgFlowMaker flow with the SCF and DDK jobs
    shared by both branches, that the scissored chain is warm-started from the
    no-scissor DDE through the 1WF (get1wf/ird1wf) dependency edge, that
    ``dfpt_sciss`` appears only in the scissored branch, and that the two
    branches keep separate MrgDdb/Anaddb chains so that the two DDBs are never
    merged. It also checks that the ``shg_scissor_combined_flow`` job wrapper
    accepts the structure and band gap as outputs of an upstream job.

    Parameters
    ----------
    abinit_test_dir
        Path to the ABINIT test directory.
    clean_dir
        Fixture to provide a clean working directory.
    """
    import abipy.core.abinit_units as abu
    from abipy.abio.input_tags import DDE
    from jobflow import Flow
    from jobflow import job as jobflow_job
    from pymatgen.core.structure import Structure

    from atomate2.abinit.flows.dfpt_core import (
        ShgFlowMaker,
        ShgScissorCombinedFlowMaker,
        shg_scissor_combined_flow,
    )
    from atomate2.abinit.jobs.core import StaticMaker
    from atomate2.abinit.sets.core import ShgStaticSetGenerator

    test_dir = (
        abinit_test_dir / "flows" / "dfpt_core" / "ShgFlowMaker" / "silicon_carbide_shg"
    )
    structure = Structure.from_file(test_dir / "initial_structure.json.gz")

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
    maker = replace(ShgScissorCombinedFlowMaker(scissor=1.0), static_maker=static_maker)
    assert maker.scissor == 1.0
    flow = maker.make(structure)
    assert isinstance(flow, Flow)

    jobs = [job for job, _ in flow.iterflow()]
    names = [job.name for job in jobs]

    # Shared jobs appear only once; the scissored chain adds its own
    # generate_perts, MrgDdb and Anaddb on top of the usual flow
    assert names.count("Scf calculation") == 1
    assert sum(n.startswith("DDK calculation -") for n in names) == 3
    pert_jobs = [j for j in jobs if j.name.startswith("generate_perts")]
    assert {j.name for j in pert_jobs} == {"generate_perts", "generate_perts (scissor)"}
    mrgddb_jobs = [j for j in jobs if j.name.startswith("Merge DDB")]
    anaddb_jobs = [j for j in jobs if j.name.startswith("Anaddb")]
    assert {j.name for j in mrgddb_jobs} == {"Merge DDB", "Merge DDB (scissor)"}
    assert {j.name for j in anaddb_jobs} == {"Anaddb", "Anaddb (scissor)"}

    pert_plain = next(j for j in pert_jobs if j.name == "generate_perts")
    pert_sciss = next(j for j in pert_jobs if j.name == "generate_perts (scissor)")
    plain_kw = pert_plain.as_dict()["function_kwargs"]
    sciss_kw = pert_sciss.as_dict()["function_kwargs"]

    # dfpt_sciss and the 1WF warm-start dependency only in the scissored branch
    dde_1wf_dep = f"{DDE}:1WF"
    plain_gen = plain_kw["dde_maker"]["input_set_generator"]
    assert "dfpt_sciss" not in plain_gen["user_abinit_settings"]
    assert dde_1wf_dep not in plain_gen["prev_outputs_deps"]
    sciss_gen = sciss_kw["dde_maker"]["input_set_generator"]
    assert sciss_gen["user_abinit_settings"]["dfpt_sciss"] == pytest.approx(
        1.0 * abu.eV_Ha
    )
    assert dde_1wf_dep in sciss_gen["prev_outputs_deps"]
    # the warm start points at the no-scissor DDE dirs of pert_plain
    # (one per direction): get1wf (RF restart) edge pert_plain -> pert_sciss
    assert sciss_kw["dde_warm_start_from"]["uuid"] == pert_plain.uuid
    assert pert_plain.uuid in pert_sciss.input_uuids

    # The two branches keep separate chains and the two DDBs are never merged:
    # each MrgDdb only sees its own branch's perturbation job, and each Anaddb
    # only sees the MrgDdb of its own branch
    assert set(next(j for j in mrgddb_jobs if j.name == "Merge DDB").input_uuids) == {
        pert_plain.uuid
    }
    assert set(
        next(j for j in mrgddb_jobs if j.name == "Merge DDB (scissor)").input_uuids
    ) == {pert_sciss.uuid}
    scf_uuid = next(j.uuid for j in jobs if j.name == "Scf calculation")
    for job in anaddb_jobs:
        mrgddb_name = job.name.replace("Anaddb", "Merge DDB")
        mrgddb_uuid = next(j.uuid for j in mrgddb_jobs if j.name == mrgddb_name)
        # the Anaddb job sees its branch's merged DDB and the SCF structure
        assert set(job.input_uuids) == {mrgddb_uuid, scf_uuid}
    for job in jobs:
        inputs = set(job.input_uuids)
        in_plain = {pert_plain.uuid} & inputs
        in_sciss = {pert_sciss.uuid} & inputs
        assert not (in_plain and in_sciss), f"job {job.name} depends on both branches"

    # The job wrapper takes the structure and band gap as upstream job
    # outputs (resolved at run time, where the scissor is computed)
    @jobflow_job
    def bs_job(struct):
        return {"bandgap": 1.1, "structure": struct}

    bs = bs_job(structure)
    wrapped = shg_scissor_combined_flow(
        ShgFlowMaker(), bs.output.structure, bs.output.bandgap, bandgap_low=0.6
    )
    assert bs.uuid in wrapped.input_uuids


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
