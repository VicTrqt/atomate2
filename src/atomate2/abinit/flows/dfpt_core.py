"""Core DFPT abinit flow makers."""

from __future__ import annotations

import itertools
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import abipy.core.abinit_units as abu
from abipy.abio.input_tags import DDE
from jobflow import Flow

from atomate2.abinit.flows.dfpt_base import DfptFlowMaker
from atomate2.abinit.jobs.anaddb import AnaddbDfptDteMaker, AnaddbPhBandsDOSMaker
from atomate2.abinit.jobs.core import StaticMaker, WfqMaker
from atomate2.abinit.jobs.mrgdv import MrgdvMaker
from atomate2.abinit.jobs.response import (
    DdeMaker,
    DdkMaker,
    DteMaker,
    PhononResponseMaker,
    get_jobs,
)
from atomate2.abinit.powerups import update_user_abinit_settings
from atomate2.abinit.sets.core import PhononsStaticSetGenerator, ShgStaticSetGenerator

if TYPE_CHECKING:
    from jobflow import Maker
    from pymatgen.core.structure import Structure

    from atomate2.abinit.jobs.base import BaseAbinitMaker

__all__ = ["PhononMaker", "ShgFlowMaker"]


@dataclass
class ShgFlowMaker(DfptFlowMaker):
    """
    Maker to compute the static second-harmonic generation (SHG) tensor.

    This maker uses DFPT to compute the electronic contribution to the static
    second-harmonic generation (chi-2) tensor. The workflow includes DDK, DDE,
    and DTE calculations, followed by ANADDB analysis to extract the SHG tensor.

    Parameters
    ----------
    name : str
        Name of the flows produced by this maker.
    use_dde_sym : bool
        If True, use symmetries for DDE calculations. Default is False
        (required for DTE calculations).
    static_maker : .BaseAbinitMaker
        The maker for the static calculation. Defaults to StaticMaker with
        ShgStaticSetGenerator.
    ddk_maker : .BaseAbinitMaker
        The maker for DDK calculations. Defaults to DdkMaker.
    dde_maker : .BaseAbinitMaker
        The maker for DDE calculations. Defaults to DdeMaker.
    dte_maker : .BaseAbinitMaker
        The maker for DTE calculations. Defaults to DteMaker.
    anaddb_maker : .Maker or None
        The maker to analyze the merged DDB with ANADDB. Defaults to
        AnaddbDfptDteMaker.
    scissor : float or None
        Scissor correction to the band gap, in eV. If None (default), the
        standard no-scissor flow is built. If set, :meth:`make` builds a
        single flow computing the SHG both without and with the scissor,
        as returned by :meth:`with_scissor_combined`.
    """

    name: str = "DFPT Chi2 SHG"
    use_dde_sym: bool = False
    static_maker: BaseAbinitMaker = field(
        default_factory=lambda: StaticMaker(input_set_generator=ShgStaticSetGenerator())
    )
    ddk_maker: BaseAbinitMaker = field(default_factory=DdkMaker)
    dde_maker: BaseAbinitMaker = field(default_factory=DdeMaker)
    dte_maker: BaseAbinitMaker = field(default_factory=DteMaker)
    anaddb_maker: Maker | None = field(default_factory=AnaddbDfptDteMaker)
    scissor: float | None = None

    @classmethod
    def with_scissor(cls, scissor: float) -> ShgFlowMaker:
        """
        Create an ShgFlowMaker with scissor correction to the band gap.

        This classmethod creates a maker configured to compute the electronic
        contribution to the static SHG tensor with a rigid shift applied to
        the conduction bands (scissor operator). The scissor correction is
        useful when the ground-state calculation underestimates the band gap.

        Parameters
        ----------
        scissor : float
            The scissor correction to apply to the band gap, in eV. This
            value rigidly shifts the conduction bands upward to correct for
            band gap underestimation.

        Returns
        -------
        ShgFlowMaker
            An ShgFlowMaker instance configured with the specified scissor
            correction and optimized calculation parameters.
        """
        return cls(
            static_maker=StaticMaker(
                input_set_generator=ShgStaticSetGenerator(
                    user_abinit_settings={
                        "nstep": 500,
                        "toldfe": 1e-22,
                        "autoparal": 1,
                        "npfft": 1,
                        "dfpt_sciss": scissor * abu.eV_Ha,
                    },
                    factory_kwargs={
                        "smearing": "nosmearing",
                        "spin_mode": "unpolarized",
                        "kppa": 3000,
                        "nbdbuf": 0,
                    },
                )
            ),
            name="DFPT Chi2 SHG with scissor",
        )

    @classmethod
    def with_scissor_combined(cls, scissor: float) -> ShgFlowMaker:
        """
        Create an ShgFlowMaker computing the SHG with and without scissor in one flow.

        The scheme-L scissor operator (``dfpt_sciss``) only modifies the
        electric-field Sternheimer solves, so the SCF and DDK jobs are shared
        by both branches of the flow. The flow is organized as:

        - a shared SCF job followed by the shared DDK jobs,
        - the DDE jobs without scissor,
        - then, in parallel, the no-scissor chain (DTE reading the DDE 1WF/1DEN
          files, MrgDdb, Anaddb) and the scissored DDE jobs, which are
          warm-started from the no-scissor DDE by reading its 1WF files as the
          initial guess (ABINIT RF restart, ``get1wf``/``ird1wf`` mechanism)
          and carry ``dfpt_sciss``,
        - finally the scissored chain with its own DTE, MrgDdb and Anaddb.

        The two DDBs are never merged: each branch has its own MrgDdb and
        Anaddb jobs. The warm start only applies at the DDE level (the PEAD
        DTE performs no iterative solve), so with the same ``tolwfr`` both
        branches reproduce the standalone no-scissor and with-scissor flows,
        with only the scissored DDE needing fewer iterations.

        Parameters
        ----------
        scissor : float
            The scissor correction to apply to the band gap, in eV.

        Returns
        -------
        ShgFlowMaker
            An ShgFlowMaker instance whose :meth:`make` builds the combined
            two-branch flow.
        """
        return cls(
            scissor=scissor,
            name="DFPT Chi2 SHG with and without scissor",
        )

    def make(
        self,
        structure: Structure | None = None,
        restart_from: str | Path | None = None,
    ) -> Flow:
        """
        Create the SHG flow, or the combined no-scissor/with-scissor flow.

        If :attr:`scissor` is None, this is the standard no-scissor flow of
        :meth:`DfptFlowMaker.make`. Otherwise a single flow is built that
        computes the SHG both without and with the scissor correction, with
        shared SCF and DDK jobs and two separate DDE/DTE/MrgDdb/Anaddb chains.

        Parameters
        ----------
        structure : Structure or None
            A pymatgen Structure object. If None, the structure should be
            provided through the restart_from directory.
        restart_from : str or Path or None
            Path to a previous calculation directory to restart from.

        Returns
        -------
        Flow
            A jobflow Flow with the SHG jobs.
        """
        if self.scissor is None:
            return super().make(structure=structure, restart_from=restart_from)
        return self._make_with_scissor(structure=structure, restart_from=restart_from)

    def _make_with_scissor(
        self,
        structure: Structure | None = None,
        restart_from: str | Path | None = None,
    ) -> Flow:
        """
        Build the combined flow computing the SHG with and without scissor.

        See :meth:`with_scissor_combined` for the structure of the flow. The
        scissored DDE jobs read the 1WF files of the corresponding no-scissor
        DDE job (ABINIT RF restart) and are the only jobs carrying
        ``dfpt_sciss``. Each branch is closed by its own MrgDdb and Anaddb
        jobs, so the two DDBs are never merged.
        """
        if not (self.ddk_maker and self.dde_maker and self.dte_maker):
            raise ValueError(
                "The combined scissor flow requires ddk_maker, dde_maker and "
                "dte_maker to be provided."
            )

        jobs = []
        static_job = self.static_maker.make(
            structure=structure, restart_from=restart_from
        )
        jobs.append(static_job)
        scf_output = static_job.output.dir_name

        # Shared DDK jobs: the scissor only acts on the E-field
        # Sternheimer solves, not on the DDK calculations.
        perturbations = [{"idir": 1}, {"idir": 2}, {"idir": 3}]
        ddk_jobs = []
        outputs: dict[str, list] = {"dirs": []}
        for ipert, pert in enumerate(perturbations):
            ddk_job = self.ddk_maker.make(
                perturbation=pert,
                prev_outputs=scf_output,
            )
            ddk_job.append_name(f" - {ipert + 1}/{len(perturbations)}", dynamic=False)
            ddk_jobs.append(ddk_job)
            outputs["dirs"].append(ddk_job.output.dir_name)
        ddk_calcs = Flow(ddk_jobs, outputs)
        jobs.append(ddk_calcs)
        ddk_dirs = ddk_calcs.output["dirs"]

        # Ground-state input used to generate the perturbation list
        gsinput = self.static_maker.input_set_generator.get_input_set(
            structure=structure, restart_from=restart_from
        ).abinit_input
        gsinput = gsinput.deepcopy()
        gsinput.pop_vars(["autoparal"])
        gsinput.pop_par_vars(all=True)

        # DDE without scissor (use_dde_sym is always False here, as required
        # for DTE calculations)
        dde_perts = [{"idir": 1}, {"idir": 2}, {"idir": 3}]
        dde_prev = [scf_output, *ddk_dirs]
        dde_jobs = get_jobs(dde_perts, rf_maker=self.dde_maker, prev_outputs=dde_prev)
        # prtwf=1 so that the DTE and the scissored DDE can read the 1WF files
        dde_jobs = [update_user_abinit_settings(j, {"prtwf": 1}) for j in dde_jobs]
        dde_dirs = [j.output.dir_name for j in dde_jobs]
        jobs.extend(dde_jobs)

        # DTE perturbations, shared by both branches
        dte_perts = gsinput.abiget_irred_dteperts(
            phonon_pert=False, workdir=Path.cwd() / "dte"
        )
        if self.dte_skip_permutations:
            perts_to_skip: list = []
            reduced_perts = []
            for pert in dte_perts:
                p = (
                    (pert.i1pert, pert.i1dir),
                    (pert.i2pert, pert.i2dir),
                    (pert.i3pert, pert.i3dir),
                )
                if p not in perts_to_skip:
                    reduced_perts.append(pert)
                    perts_to_skip.extend(itertools.permutations(p))
            dte_perts = reduced_perts

        # No-scissor chain: DTE reading the no-scissor DDE 1WF/1DEN files,
        # then MrgDdb and Anaddb on the merged DDB
        dte_jobs = get_jobs(
            dte_perts, rf_maker=self.dte_maker, prev_outputs=[scf_output, *dde_dirs]
        )
        dte_dirs = [j.output.dir_name for j in dte_jobs]
        jobs.extend(dte_jobs)
        if self.mrgddb_maker:
            mrgddb_job = self.mrgddb_maker.make(prev_outputs=[dde_dirs, dte_dirs])
            jobs.append(mrgddb_job)
            if self.anaddb_maker:
                jobs.append(
                    self.anaddb_maker.make(
                        structure=static_job.output.structure,
                        prev_outputs=mrgddb_job.output.dir_name,
                    )
                )

        # Scissored DDE, warm-started from the no-scissor DDE of the same
        # direction by reading its 1WF files (get1wf/ird1wf RF restart) and
        # carrying dfpt_sciss
        sciss_dde_maker = deepcopy(self.dde_maker)
        sciss_dde_maker.name = "DDE calculation (scissor)"
        sciss_gen = sciss_dde_maker.input_set_generator
        sciss_gen.user_abinit_settings = {
            **sciss_gen.user_abinit_settings,
            "dfpt_sciss": self.scissor * abu.eV_Ha,
        }
        sciss_gen.prev_outputs_deps = (*sciss_gen.prev_outputs_deps, f"{DDE}:1WF")
        sciss_dde_prev = [[*dde_prev, dde_dir] for dde_dir in dde_dirs]
        sciss_dde_jobs = get_jobs(
            dde_perts, rf_maker=sciss_dde_maker, prev_outputs=sciss_dde_prev
        )
        sciss_dde_jobs = [
            update_user_abinit_settings(j, {"prtwf": 1}) for j in sciss_dde_jobs
        ]
        sciss_dde_dirs = [j.output.dir_name for j in sciss_dde_jobs]
        jobs.extend(sciss_dde_jobs)

        # Scissored chain: its own DTE, MrgDdb and Anaddb jobs. The scissored
        # DDB is never merged with the no-scissor one.
        sciss_dte_maker = deepcopy(self.dte_maker)
        sciss_dte_maker.name = "DTE calculation (scissor)"
        sciss_dte_jobs = get_jobs(
            dte_perts,
            rf_maker=sciss_dte_maker,
            prev_outputs=[scf_output, *sciss_dde_dirs],
        )
        sciss_dte_dirs = [j.output.dir_name for j in sciss_dte_jobs]
        jobs.extend(sciss_dte_jobs)
        if self.mrgddb_maker:
            sciss_mrgddb_maker = replace(self.mrgddb_maker, name="Merge DDB (scissor)")
            sciss_mrgddb_job = sciss_mrgddb_maker.make(
                prev_outputs=[sciss_dde_dirs, sciss_dte_dirs]
            )
            jobs.append(sciss_mrgddb_job)
            if self.anaddb_maker:
                sciss_anaddb_maker = replace(self.anaddb_maker, name="Anaddb (scissor)")
                jobs.append(
                    sciss_anaddb_maker.make(
                        structure=static_job.output.structure,
                        prev_outputs=sciss_mrgddb_job.output.dir_name,
                    )
                )

        return Flow(jobs, output=[j.output for j in jobs], name=self.name)


@dataclass
class PhononMaker(DfptFlowMaker):
    """
    Maker to generate phonon band structure and density of states flow.

    This maker uses DFPT to compute phonon properties including band structure
    and DOS. It can optionally include DDE calculations (for Born effective
    charges and dielectric tensor), WFQ calculations, and ANADDB post-processing
    for interpolated phonon bands and thermodynamic properties.

    Parameters
    ----------
    name : str
        Name of the flows produced by this maker.
    with_dde : bool
        If True, include DDK and DDE calculations to compute Born effective
        charges and dielectric tensor. Default is True. If False (e.g. for
        metals), ``dipdip 0`` is set in the anaddb input unless the user set
        ``dipdip`` explicitly.
    run_anaddb : bool
        If True, run ANADDB to analyze the merged DDB and compute phonon
        bands, DOS, and thermodynamic properties. Default is True.
    run_mrgdv : bool
        If True, merge first-order potential (POT) files. Default is False.
    static_maker : .BaseAbinitMaker
        The maker for the static calculation. Defaults to StaticMaker with
        PhononsStaticSetGenerator.
    ddk_maker : .BaseAbinitMaker or None
        The maker for DDK calculations. Defaults to DdkMaker. Set to None
        if with_dde is False.
    dde_maker : .BaseAbinitMaker or None
        The maker for DDE calculations. Defaults to DdeMaker. Set to None
        if with_dde is False.
    phonon_maker : .BaseAbinitMaker
        The maker for phonon (atomic displacement) calculations. Defaults
        to PhononResponseMaker.
    mrgdv_maker : .Maker or None
        The maker to merge POT files. Defaults to MrgdvMaker.
    anaddb_maker : .Maker or None
        The maker to analyze the merged DDB with ANADDB. Defaults to
        AnaddbPhBandsDOSMaker.
    wfq_maker : .BaseAbinitMaker
        The maker for wavefunctions at q-points calculations. Defaults to
        WfqMaker.
    qptopt : int or None
        Option for q-point generation. Default is 1.

    Notes
    -----
    Q-point mesh specification (inherited from DfptFlowMaker):
        You can specify the phonon q-point mesh using one of four methods
        (only one can be used at a time):

        - Default (recommended for high-throughput):
            If qpt_list, ngqpt, and user_qpoints_settings are all None,
            the q-point grid automatically matches the k-point mesh from
            the ground state calculation. This ensures consistency and
            enables full anaddb post-processing.
        - qpt_list : list[list]
            Explicit list of q-points for phonon calculations.
            Note: anaddb post-processing (phonon bands and DOS) is not
            available with explicit q-point lists. For full phonon
            analysis, use ngqpt or user_qpoints_settings to define a
            uniform q-point grid.
        - ngqpt : list
            Monkhorst-Pack grid divisions (e.g., [4, 4, 4]) to explicitly
            define a uniform q-point grid different from the k-point mesh.
        - user_qpoints_settings : dict or KSampling
            Custom q-point settings for uniform grids, e.g.,
            {"reciprocal_density": 1000} or a KSampling object.
    """

    name: str = "Phonon Flow"
    with_dde: bool = True
    run_anaddb: bool = True
    run_mrgdv: bool = False
    static_maker: BaseAbinitMaker = field(
        default_factory=lambda: StaticMaker(
            input_set_generator=PhononsStaticSetGenerator()
        )
    )
    ddk_maker: BaseAbinitMaker | None = field(default_factory=DdkMaker)
    dde_maker: BaseAbinitMaker | None = field(default_factory=DdeMaker)
    phonon_maker: BaseAbinitMaker = field(default_factory=PhononResponseMaker)
    mrgdv_maker: Maker | None = field(default_factory=MrgdvMaker)
    anaddb_maker: Maker | None = field(default_factory=AnaddbPhBandsDOSMaker)
    wfq_maker: BaseAbinitMaker = field(default_factory=WfqMaker)
    qptopt: int | None = 1

    def __post_init__(self) -> None:
        """
        Configure makers based on run flags.

        This method conditionally disables certain calculations based on the
        with_dde, run_mrgdv, and run_anaddb flags. When with_dde is False,
        both DDK and DDE makers are set to None. When run_mrgdv is False,
        the mrgdv_maker is set to None. When run_anaddb is False, the
        anaddb_maker is set to None. The resulting configuration is then
        validated by :meth:`DfptFlowMaker.__post_init__`.
        """
        if not self.with_dde:
            # DDK is a prerequisite for DDE, so both are disabled together
            self.ddk_maker = None
            self.dde_maker = None
            self._disable_dipdip()

        if not self.run_mrgdv:
            self.mrgdv_maker = None

        if not self.run_anaddb:
            self.anaddb_maker = None

        # Validate the resulting combination of makers
        super().__post_init__()

    def _disable_dipdip(self) -> None:
        """
        Set ``dipdip 0`` in the anaddb input when there are no DDE calculations.

        Without DDE (e.g. metals) the BECs and the dielectric tensor are not
        available, so the dipole-dipole part of the interatomic force
        constants cannot be computed. A ``dipdip`` set by the user (in
        ``user_abinit_settings`` or ``factory_kwargs``) is kept.
        The anaddb maker is copied, not changed in place.
        """
        generator = getattr(self.anaddb_maker, "input_set_generator", None)
        if generator is None or "dipdip" in {
            **generator.user_abinit_settings,
            **generator.factory_kwargs,
        }:
            return
        generator = replace(
            generator,
            user_abinit_settings={**generator.user_abinit_settings, "dipdip": 0},
        )
        self.anaddb_maker = replace(self.anaddb_maker, input_set_generator=generator)
