"""Core DFPT abinit flow makers."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import abipy.core.abinit_units as abu
from abipy.abio.input_tags import DDE
from jobflow import Flow, Response, job

from atomate2.abinit.flows.dfpt_base import DfptFlowMaker
from atomate2.abinit.jobs.anaddb import AnaddbDfptDteMaker, AnaddbPhBandsDOSMaker
from atomate2.abinit.jobs.core import StaticMaker, WfqMaker
from atomate2.abinit.jobs.mrgdv import MrgdvMaker
from atomate2.abinit.jobs.response import (
    DdeMaker,
    DdkMaker,
    DteMaker,
    PhononResponseMaker,
    generate_perts,
)
from atomate2.abinit.sets.core import PhononsStaticSetGenerator, ShgStaticSetGenerator

if TYPE_CHECKING:
    from pathlib import Path

    from jobflow import Maker
    from pymatgen.core.structure import Structure

    from atomate2.abinit.jobs.base import BaseAbinitMaker

__all__ = ["PhononMaker", "ShgFlowMaker", "shg_scissor_combined_flow"]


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
        by both branches of the flow. The flow is the usual no-scissor
        :class:`ShgFlowMaker` flow (shared SCF and DDK, DDE, DTE, MrgDdb,
        Anaddb), with a second chain grafted onto the no-scissor DDE
        outputs: scissored DDE jobs, warm-started from the no-scissor DDE by
        reading its 1WF files as the initial guess (ABINIT RF restart,
        ``get1wf``/``ird1wf`` mechanism) and carrying ``dfpt_sciss``, then
        their own DTE, MrgDdb and Anaddb.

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
        Build the combined flow by grafting a scissored chain onto the usual flow.

        The no-scissor branch is the standard :meth:`DfptFlowMaker.make`
        flow, built unchanged (shared SCF and DDK jobs, DDE, DTE, MrgDdb,
        Anaddb). On top of it, a second chain is appended: a scissored
        DDE/DTE ``generate_perts`` flow whose DDE jobs are warm-started from
        the no-scissor DDE 1WF files (via ``dde_warm_start_from``) and
        carry ``dfpt_sciss``, closed by its own MrgDdb and Anaddb jobs. The
        two DDBs are never merged.
        """
        if not (self.ddk_maker and self.dde_maker and self.dte_maker):
            raise ValueError(
                "The combined scissor flow requires ddk_maker, dde_maker and "
                "dte_maker to be provided."
            )

        # The usual no-scissor SHG flow, built by the parent class
        base_flow = super().make(structure=structure, restart_from=restart_from)
        static_job = base_flow.jobs[0]
        ddk_calcs = base_flow.jobs[1]
        pert_plain = next(
            job
            for job in base_flow.jobs
            if getattr(getattr(job, "function", None), "__name__", None)
            == "generate_perts"
        )

        # Scissored DDE maker: same as the no-scissor one, plus dfpt_sciss
        # and the dde:1WF dependency used to read the no-scissor DDE 1WF
        # files as the initial guess (ABINIT RF restart)
        sciss_dde_maker = deepcopy(self.dde_maker)
        sciss_dde_maker.name = "DDE calculation (scissor)"
        sciss_gen = sciss_dde_maker.input_set_generator
        sciss_gen.user_abinit_settings = {
            **sciss_gen.user_abinit_settings,
            "dfpt_sciss": self.scissor * abu.eV_Ha,
        }
        sciss_gen.prev_outputs_deps = (*sciss_gen.prev_outputs_deps, f"{DDE}:1WF")
        sciss_dte_maker = deepcopy(self.dte_maker)
        sciss_dte_maker.name = "DTE calculation (scissor)"

        # Scissored DDE + DTE chain, warm-started from the no-scissor DDE
        # (still linked to the shared SCF and DDK outputs). The dependency
        # on pert_plain creates the warm-start edge in the flow graph.
        pert_sciss = generate_perts(
            gsinput=static_job.output.input.abinit_input,
            scf_output=static_job.output.dir_name,
            ddk_output=ddk_calcs.output["dirs"],
            skip_dte_permutations=self.dte_skip_permutations,
            use_dde_symmetries=self.use_dde_sym,
            ngqpt=self.ngqpt,
            qptopt=self.qptopt,
            qpt_list=self.qpt_list,
            user_qpoints_settings=self.user_qpoints_settings,
            dde_maker=sciss_dde_maker,
            dte_maker=sciss_dte_maker,
            dde_warm_start_from=pert_plain.output["dirs"]["dde"],
        )
        pert_sciss.append_name(" (scissor)", dynamic=False)

        jobs: list = [base_flow, pert_sciss]

        # The scissored chain gets its own MrgDdb and Anaddb jobs, so that the
        # scissored DDB is never merged with the no-scissor one
        if self.mrgddb_maker:
            sciss_mrgddb_job = replace(
                self.mrgddb_maker, name="Merge DDB (scissor)"
            ).make(
                prev_outputs=[
                    pert_sciss.output["dirs"]["dde"],
                    pert_sciss.output["dirs"]["dte"],
                ]
            )
            jobs.append(sciss_mrgddb_job)
            if self.anaddb_maker:
                jobs.append(
                    replace(self.anaddb_maker, name="Anaddb (scissor)").make(
                        structure=static_job.output.structure,
                        prev_outputs=sciss_mrgddb_job.output.dir_name,
                    )
                )

        return Flow(jobs, output=[j.output for j in jobs], name=self.name)


@job
def shg_scissor_combined_flow(
    maker: ShgFlowMaker,
    structure: Structure,
    bandgap: float,
    lda_bandgap: float = 0.0,
    restart_from: str | Path | None = None,
) -> Response:
    """
    Build the combined no-scissor/with-scissor SHG flow at run time.

    Job wrapper around :meth:`ShgFlowMaker.make` for the case where the
    scissor is only known as the output of a previous job (e.g. the band gap
    of an upstream band structure calculation). The arguments of a job are
    resolved at run time, so ``structure`` and ``bandgap`` may be output
    references of upstream jobs; the scissor is computed inside this job as
    ``bandgap - lda_bandgap`` (references do not support arithmetic at flow
    construction time). Example:

    .. code-block:: python

        flow = Flow(
            [
                bs_job,
                shg_scissor_combined_flow(
                    ShgFlowMaker(),
                    bs_job.output.structure,
                    bs_job.output.bandgap,
                    lda_bandgap=lda_gap,
                ),
            ]
        )

    Parameters
    ----------
    maker : ShgFlowMaker
        The maker used to build the flow. Its ``scissor`` field is overridden
        with ``bandgap - lda_bandgap``.
    structure : Structure
        A pymatgen Structure object (or the output of a previous job
        providing one).
    bandgap : float
        The band gap to correct, in eV (or the output of a previous job
        providing one).
    lda_bandgap : float
        The reference (e.g. LDA) band gap that the scissor corrects for,
        in eV. Default is 0.0.
    restart_from : str or Path or None
        Path to a previous calculation directory to restart from.

    Returns
    -------
    Response
        A jobflow Response replacing this job with the combined flow.
    """
    scissor = bandgap - lda_bandgap
    return Response(
        replace=replace(maker, scissor=scissor).make(
            structure=structure, restart_from=restart_from
        )
    )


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
