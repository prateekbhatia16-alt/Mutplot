#!/usr/bin/env python3
"""
B-ALL Tumor-Only VCF Batch Analyzer
=====================================
Analyzes up to 200 annotated VCF files (B-ALL, tumor-only).

Filtering pipeline
------------------
  1. FILTER == PASS
  2. Standard QC  : DP ≥ 20, ALT reads ≥ 5, VAF ≥ 5 %, MQ ≥ 20, low strand bias
  3. Population AF: gnomAD / 1000G / ExAC / ESP ≤ 1 %
  4. Somatic VAF  : ≥ 5 % (≥ 2 % for known hotspots)
  5. AMP Tier     : Tier 1 OR Tier 2 (AMP/ASCO/CAP 2017)
  6. ACMG class   : Pathogenic / Likely-Pathogenic / VUS
  7. Gene panel   : leukemogenesis-relevant B-ALL genes

Supports VEP (CSQ) and ANNOVAR annotated VCFs (auto-detected).

Usage
-----
  python ball_vcf_analyzer.py --vcf-dir /path/to/vcfs --output report.pdf
  python ball_vcf_analyzer.py --vcf-dir /path/to/vcfs --output report.pdf --config config.yaml
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import re
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── matplotlib (non-interactive) ───────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ── ReportLab ──────────────────────────────────────────────────────────────────
from reportlab.lib import colors as rl_colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    from cyvcf2 import VCF
    VCF_BACKEND = "cyvcf2"
except ImportError:
    raise SystemExit(
        "cyvcf2 is required: pip install cyvcf2  (or see requirements.txt)"
    )

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ball_analyzer")

# ══════════════════════════════════════════════════════════════════════════════
# 1.  CONSTANTS & CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

# ── QC thresholds (tumor-only) ────────────────────────────────────────────────
DEFAULT_QC = dict(
    min_depth        = 20,     # total read depth
    min_alt_reads    = 5,      # alt-allele supporting reads
    min_vaf          = 0.05,   # 5 %
    min_mq           = 20,     # mapping quality (MQ INFO field)
    max_sb_pvalue    = 100.0,  # Phred-scaled strand bias (FS or SB)
    min_gq           = 20,     # genotype quality (FORMAT GQ)
)

# ── Population-AF thresholds ──────────────────────────────────────────────────
DEFAULT_POP = dict(
    gnomad_af  = 0.01,
    kg_af      = 0.01,
    exac_af    = 0.01,
    esp_af     = 0.01,
)

# ── Somatic-VAF thresholds ────────────────────────────────────────────────────
VAF_STANDARD = 0.05
VAF_HOTSPOT  = 0.02   # lower threshold for recurrent hotspot codons

# ── B-ALL / leukemogenesis gene panel ─────────────────────────────────────────
BALL_GENES: frozenset[str] = frozenset({
    # Transcription factors & B-cell development
    "PAX5","EBF1","IKZF1","IKZF2","IKZF3","TCF3","E2A","PBX1",
    "MYC","BCL2","BCL6","VPREB1","RAG1","RAG2","DNTT",
    "FOXO3","FOXO4","LMO2","GATA1","GATA2","GATA3",
    # JAK-STAT & cytokine signalling
    "JAK1","JAK2","JAK3","STAT5B","STAT3","STAT5A",
    "IL7R","CRLF2","TSLP","EPOR","MPL",
    # RAS-MAPK
    "NRAS","KRAS","HRAS","BRAF","RAF1","MAP2K1","MAP2K2",
    "NF1","PTPN11","CBL","SOS1","RRAS","RIT1","SPRED1",
    # RTK / kinase
    "FLT3","KIT","ABL1","ABL2","PDGFRB","PDGFRA",
    "FGFR1","CSF1R","NTRK3",
    # Fusion / translocation partners
    "BCR","ETV6","RUNX1","RUNX1T1","KMT2A","MLL",
    "MLLT3","MLLT10","MLLT1","NUP98","NUP214","SET","EML1",
    "NUTM1","MEF2D","ZNF384","DUX4","CDX2","ZMYM2",
    # PI3K-AKT-mTOR
    "PTEN","PIK3CA","PIK3R1","PIK3R2",
    "AKT1","AKT2","AKT3","MTOR","TSC1","TSC2",
    # Epigenetic regulators
    "CREBBP","EP300","KDM6A","SETD2","NSD2","WHSC1",
    "DOT1L","EZH2","EZH1","DNMT3A","TET2","TET1",
    "IDH1","IDH2","ASXL1","ASXL2","PHF6",
    # Tumour suppressors & cell-cycle
    "TP53","RB1","CDKN2A","CDKN2B","BTG1","BTG2","WT1",
    # Cohesin complex
    "STAG2","RAD21","SMC1A","SMC3",
    # Splicing
    "SF3B1","U2AF1","SRSF2","ZRSR2",
    # Other recurrently mutated
    "DDX3X","FBXW7","NOTCH1","PTPN2","ZEB2",
    "MME","MS4A1","CD19","CD22","CBLB",
})

# ── Known B-ALL hotspot residues (gene:AAchange) ──────────────────────────────
HOTSPOT_RESIDUES: frozenset[str] = frozenset({
    "NRAS:G12","NRAS:G13","NRAS:Q61",
    "KRAS:G12","KRAS:G13","KRAS:Q61",
    "FLT3:D835","FLT3:ITD",
    "BRAF:V600",
    "JAK2:V617","JAK1:R683","JAK3:M511",
    "PTPN11:E76","PTPN11:A72","PTPN11:G60",
    "IDH1:R132","IDH2:R140","IDH2:R172",
    "DNMT3A:R882",
    "TP53:R175","TP53:R248","TP53:R273",
    "CREBBP:R1446",
    "PAX5:P80",
    "IKZF1:N159",
})

# ── AMP Tier keywords ─────────────────────────────────────────────────────────
# Tier I  → strong clinical significance (FDA-approved, professional guidelines)
# Tier II → potential clinical significance (investigational, other tumour types)
TIER1_CLINVAR = {
    "pathogenic",
}
TIER2_CLINVAR = {
    "likely_pathogenic",
    "conflicting_interpretations_of_pathogenicity",
    "uncertain_significance",
}
TIER1_ONCOKB = {"1", "2", "r1", "r2"}
TIER2_ONCOKB = {"3a", "3b", "4"}

# ── ACMG pathogenicity keywords ───────────────────────────────────────────────
ACMG_P  = {"pathogenic"}
ACMG_LP = {"likely_pathogenic"}
ACMG_VUS = {
    "uncertain_significance",
    "conflicting_interpretations_of_pathogenicity",
    "vus",
}
ACMG_BENIGN = {"benign", "likely_benign"}

# ── High / moderate consequence SO terms ─────────────────────────────────────
HIGH_IMPACT = {
    "transcript_ablation",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "stop_gained",
    "frameshift_variant",
    "stop_lost",
    "start_lost",
}
MODERATE_IMPACT = {
    "inframe_insertion",
    "inframe_deletion",
    "missense_variant",
    "protein_altering_variant",
    "transcript_amplification",
    "splice_region_variant",
}

# ── Colour palette for PDF / plots ────────────────────────────────────────────
PALETTE = {
    "tier1"  : "#C0392B",
    "tier2"  : "#E67E22",
    "p"      : "#8E44AD",
    "lp"     : "#2980B9",
    "vus"    : "#27AE60",
    "pass"   : "#2ECC71",
    "fail"   : "#E74C3C",
    "header" : "#1A3A5C",
    "row_odd": "#F4F7FB",
    "row_eve": "#FFFFFF",
}


# ══════════════════════════════════════════════════════════════════════════════
# 2.  DATA CLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class VariantRecord:
    sample_id   : str
    chrom       : str
    pos         : int
    ref         : str
    alt         : str
    filter_pass : bool
    depth       : int
    alt_reads   : int
    vaf         : float
    mq          : float
    gq          : float
    fs          : float
    # annotation
    gene        : str
    transcript  : str
    consequence : str
    hgvsc       : str
    hgvsp       : str
    exon        : str
    # population AF
    gnomad_af   : float
    kg_af       : float
    exac_af     : float
    # classification
    clinvar_sig : str
    oncokb_level: str
    acmg_class  : str
    amp_tier    : str          # "Tier1", "Tier2", "Tier3", "Tier4", ""
    # flags
    in_ball_panel: bool
    is_hotspot   : bool
    # quality flags
    qc_pass      : bool
    pop_af_pass  : bool
    vaf_pass     : bool
    # raw VCF line id
    variant_id   : str = ""
    cosmic_id    : str = ""


@dataclass
class SampleStats:
    sample_id         : str
    total_variants    : int = 0
    pass_filter       : int = 0
    qc_pass           : int = 0
    pop_af_pass       : int = 0
    vaf_pass          : int = 0
    tier1             : int = 0
    tier2             : int = 0
    pathogenic        : int = 0
    likely_pathogenic : int = 0
    vus               : int = 0
    in_panel          : int = 0
    final_keep        : int = 0


# ══════════════════════════════════════════════════════════════════════════════
# 3.  VCF ANNOTATION PARSER  (VEP + ANNOVAR auto-detection)
# ══════════════════════════════════════════════════════════════════════════════

class AnnotationParser:
    """
    Detects whether a VCF was annotated by VEP (CSQ INFO field) or ANNOVAR
    (Gene.refGene / gnomAD_genome_AF / CLNSIG style fields), then extracts
    a normalised annotation dictionary from each variant record.
    """

    def __init__(self, vcf_obj):
        self.mode       = "unknown"
        self.vep_fields : List[str] = []
        self._detect(vcf_obj)

    # ── detection ─────────────────────────────────────────────────────────────
    def _detect(self, vcf_obj):
        header_str = str(vcf_obj.raw_header) if hasattr(vcf_obj, "raw_header") else ""
        if "##INFO=<ID=CSQ" in header_str or "##INFO=<ID=ANN" in header_str:
            self.mode = "vep"
            self.vep_fields = self._parse_vep_header(header_str)
            log.debug("Annotation mode: VEP (CSQ/ANN)")
        else:
            self.mode = "annovar"
            log.debug("Annotation mode: ANNOVAR (INFO fields)")

    @staticmethod
    def _parse_vep_header(raw: str) -> List[str]:
        """Extract CSQ/ANN field names from VEP header line."""
        m = re.search(
            r'##INFO=<ID=(?:CSQ|ANN),.*?Format:\s*(.*?)(?:">|$)', raw, re.DOTALL
        )
        if m:
            return [f.strip() for f in m.group(1).split("|")]
        return []

    # ── public interface ───────────────────────────────────────────────────────
    def get_annotations(self, variant) -> dict:
        """Return normalised annotation dict for a cyvcf2 variant."""
        if self.mode == "vep":
            return self._from_vep(variant)
        return self._from_annovar(variant)

    # ── VEP ───────────────────────────────────────────────────────────────────
    def _from_vep(self, variant) -> dict:
        ann = _empty_ann()
        raw = variant.INFO.get("CSQ") or variant.INFO.get("ANN")
        if not raw:
            return ann
        # pick the worst-consequence transcript in a BALL gene
        transcripts = [t.split("|") for t in str(raw).split(",")]
        best = self._pick_transcript(transcripts)
        if not best:
            best = transcripts[0]
        f = self.vep_fields

        def fget(key):
            try:
                idx = f.index(key)
                return best[idx] if idx < len(best) else ""
            except ValueError:
                return ""

        ann["gene"]        = fget("SYMBOL") or fget("Gene")
        ann["transcript"]  = fget("Feature")
        ann["consequence"] = fget("Consequence").split("&")[0].lower()
        ann["hgvsc"]       = fget("HGVSc")
        ann["hgvsp"]       = fget("HGVSp")
        ann["exon"]        = fget("EXON")
        ann["gnomad_af"]   = _float(fget("gnomAD_AF") or fget("AF"))
        ann["kg_af"]       = _float(fget("AF") or fget("1000Gp3_AF"))
        ann["exac_af"]     = _float(fget("ExAC_AF"))
        ann["clinvar_sig"] = (fget("CLIN_SIG") or fget("ClinVar_CLNSIG") or "").lower().replace(" ", "_")
        ann["oncokb_level"]= fget("ONCOKB") or fget("oncokb_level") or ""
        ann["cosmic_id"]   = fget("COSMIC_ID") or fget("Existing_variation") or ""
        return ann

    def _pick_transcript(self, transcripts: List[List[str]]) -> Optional[List[str]]:
        """Prefer highest-impact transcript in a B-ALL gene."""
        f = self.vep_fields
        sym_i  = f.index("SYMBOL")  if "SYMBOL"  in f else None
        csq_i  = f.index("Consequence") if "Consequence" in f else None
        best, best_sev = None, 999
        for t in transcripts:
            gene = (t[sym_i] if sym_i is not None and sym_i < len(t) else "").upper()
            csq  = (t[csq_i].split("&")[0].lower()
                    if csq_i is not None and csq_i < len(t) else "")
            sev  = _consequence_severity(csq)
            if gene in BALL_GENES and sev < best_sev:
                best, best_sev = t, sev
        return best

    # ── ANNOVAR ───────────────────────────────────────────────────────────────
    def _from_annovar(self, variant) -> dict:
        ann = _empty_ann()
        INFO = variant.INFO

        def iget(*keys):
            for k in keys:
                v = INFO.get(k)
                if v is not None:
                    return str(v)
            return ""

        ann["gene"]        = iget("Gene.refGene","Gene.ensGene","GENE","gene")
        ann["transcript"]  = iget("GeneDetail.refGene","Transcript")
        ann["consequence"] = iget("ExonicFunc.refGene","Func.refGene","CONSEQUENCE").lower().replace(" ","_")
        ann["hgvsc"]       = iget("HGVS_cDNA","HGVSc")
        ann["hgvsp"]       = iget("AAChange.refGene","HGVSp","HGVSP")
        ann["exon"]        = iget("EXON","exon_id")
        ann["gnomad_af"]   = _float(iget(
            "gnomAD_genome_AF","gnomAD_exome_AF","AF_gnomAD",
            "gnomad_af","gnomAD_AF","gnomAD_genome_ALL"))
        ann["kg_af"]       = _float(iget("1000g2015aug_all","AF_1000G","1000G_ALL"))
        ann["exac_af"]     = _float(iget("ExAC_ALL","ExAC_AF","exac_AF"))
        ann["esp_af"]      = _float(iget("esp6500siv2_all","ESP_AF"))
        raw_clnsig         = iget("CLNSIG","ClinVar_CLNSIG","clinvar_clnsig","CLNDN")
        ann["clinvar_sig"] = raw_clnsig.lower().replace(" ","_").replace("/","|")
        ann["oncokb_level"]= iget("ONCOKB","oncokb_level","OncoKB_Level")
        ann["cosmic_id"]   = iget("COSMIC_ID","cosmic_id","COSV","COSM")
        return ann


# ══════════════════════════════════════════════════════════════════════════════
# 4.  FILTER PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class FilterPipeline:
    def __init__(self, qc: dict, pop: dict):
        self.qc  = {**DEFAULT_QC,  **qc}
        self.pop = {**DEFAULT_POP, **pop}

    # ── 4a. PASS ──────────────────────────────────────────────────────────────
    def passes_filter(self, variant) -> bool:
        f = variant.FILTER
        if f is None:
            return True
        if isinstance(f, (list, tuple)):
            return len(f) == 0 or f == ["PASS"]
        return str(f).upper() in {"", "PASS", ".", "NONE"}

    # ── 4b. QC ────────────────────────────────────────────────────────────────
    def passes_qc(self, variant) -> Tuple[bool, dict]:
        INFO   = variant.INFO
        q      = self.qc
        flags  = {}

        # DP — try FORMAT first (more reliable for Mutect2/GATK)
        dp = _fmt_int(variant, "DP") or _int(INFO.get("DP")) or 0
        flags["dp_ok"] = dp >= q["min_depth"]

        # VAF / alt reads
        vaf, alt_reads = _get_vaf(variant)
        flags["vaf_ok"]      = vaf       >= q["min_vaf"]
        flags["altread_ok"]  = alt_reads >= q["min_alt_reads"]

        # MQ
        mq = _float(INFO.get("MQ")) or 60.0
        flags["mq_ok"] = mq >= q["min_mq"]

        # Strand bias (FS or SB Phred-scaled)
        fs = _float(INFO.get("FS")) or 0.0
        flags["sb_ok"] = fs <= q["max_sb_pvalue"]

        # GQ
        gq = _fmt_float(variant, "GQ") or 99.0
        flags["gq_ok"] = gq >= q["min_gq"]

        return all(flags.values()), flags

    # ── 4c. Population AF ────────────────────────────────────────────────────
    def passes_pop_af(self, ann: dict) -> bool:
        checks = [
            (ann.get("gnomad_af", 0.0) or 0.0) <= self.pop["gnomad_af"],
            (ann.get("kg_af",     0.0) or 0.0) <= self.pop["kg_af"],
            (ann.get("exac_af",   0.0) or 0.0) <= self.pop["exac_af"],
            (ann.get("esp_af",    0.0) or 0.0) <= self.pop["esp_af"],
        ]
        return all(checks)

    # ── 4d. Somatic VAF ───────────────────────────────────────────────────────
    def passes_somatic_vaf(self, variant, ann: dict) -> bool:
        vaf, _ = _get_vaf(variant)
        gene   = ann.get("gene", "").upper()
        hgvsp  = ann.get("hgvsp", "")
        # check hotspot
        for hs in HOTSPOT_RESIDUES:
            g, aa = hs.split(":")
            if g == gene and aa.upper() in hgvsp.upper():
                return vaf >= VAF_HOTSPOT
        return vaf >= VAF_STANDARD

    # ── 4e. AMP Tier ─────────────────────────────────────────────────────────
    @staticmethod
    def classify_amp_tier(ann: dict) -> str:
        """
        Tier 1  – strong clinical significance
                  (ClinVar P  OR OncoKB level 1/2/R1/R2)
        Tier 2  – potential clinical significance
                  (ClinVar LP/VUS OR OncoKB 3A/3B/4 OR high-impact in BALL gene)
        Tier 3  – variant of unknown significance (not in panel)
        Tier 4  – benign / likely benign
        """
        clnsig = ann.get("clinvar_sig", "").lower()
        okb    = ann.get("oncokb_level", "").lower().strip()
        gene   = ann.get("gene", "").upper()
        csq    = ann.get("consequence", "").lower()
        in_panel = gene in BALL_GENES

        # Tier 4 first
        for tok in ACMG_BENIGN:
            if tok in clnsig:
                return "Tier4"

        # Tier 1
        if any(tok in clnsig for tok in TIER1_CLINVAR) and "likely" not in clnsig:
            return "Tier1"
        if okb in TIER1_ONCOKB:
            return "Tier1"

        # Tier 2
        if any(tok in clnsig for tok in TIER2_CLINVAR):
            return "Tier2"
        if okb in TIER2_ONCOKB:
            return "Tier2"
        if in_panel and csq in HIGH_IMPACT:
            return "Tier2"
        if in_panel and csq in MODERATE_IMPACT:
            return "Tier2"

        # Tier 3
        return "Tier3"

    # ── 4f. ACMG classification ───────────────────────────────────────────────
    @staticmethod
    def classify_acmg(ann: dict) -> str:
        clnsig = ann.get("clinvar_sig", "").lower()
        if any(tok in clnsig for tok in ACMG_P) and "likely" not in clnsig:
            return "Pathogenic"
        if any(tok in clnsig for tok in ACMG_LP) or "likely_pathogenic" in clnsig:
            return "Likely_Pathogenic"
        if any(tok in clnsig for tok in ACMG_VUS):
            return "VUS"
        if any(tok in clnsig for tok in ACMG_BENIGN):
            return "Benign/LB"
        # infer from consequence when no ClinVar
        csq  = ann.get("consequence", "").lower()
        gene = ann.get("gene", "").upper()
        if gene in BALL_GENES:
            if csq in HIGH_IMPACT:
                return "VUS"
            if csq in MODERATE_IMPACT:
                return "VUS"
        return "Unclassified"

    # ── 4g. Full record builder ───────────────────────────────────────────────
    def build_record(self, variant, ann: dict, sample_id: str) -> VariantRecord:
        vaf, alt_reads = _get_vaf(variant)
        INFO  = variant.INFO
        dp    = _fmt_int(variant, "DP") or _int(INFO.get("DP")) or 0
        mq    = _float(INFO.get("MQ")) or 60.0
        gq    = _fmt_float(variant, "GQ") or 99.0
        fs    = _float(INFO.get("FS")) or 0.0

        fp   = self.passes_filter(variant)
        qcok, _ = self.passes_qc(variant)
        pok  = self.passes_pop_af(ann)
        vok  = self.passes_somatic_vaf(variant, ann)
        tier = self.classify_amp_tier(ann)
        acmg = self.classify_acmg(ann)
        gene = ann.get("gene", "").upper()

        is_hotspot = any(
            gene == hs.split(":")[0] and hs.split(":")[1].upper() in ann.get("hgvsp","").upper()
            for hs in HOTSPOT_RESIDUES
        )

        return VariantRecord(
            sample_id    = sample_id,
            chrom        = str(variant.CHROM),
            pos          = int(variant.POS),
            ref          = str(variant.REF),
            alt          = str(variant.ALT[0]) if variant.ALT else ".",
            filter_pass  = fp,
            depth        = dp,
            alt_reads    = alt_reads,
            vaf          = round(vaf, 4),
            mq           = mq,
            gq           = gq,
            fs           = fs,
            gene         = gene,
            transcript   = ann.get("transcript", ""),
            consequence  = ann.get("consequence", ""),
            hgvsc        = ann.get("hgvsc", ""),
            hgvsp        = ann.get("hgvsp", ""),
            exon         = ann.get("exon", ""),
            gnomad_af    = ann.get("gnomad_af", 0.0) or 0.0,
            kg_af        = ann.get("kg_af", 0.0)    or 0.0,
            exac_af      = ann.get("exac_af", 0.0)  or 0.0,
            clinvar_sig  = ann.get("clinvar_sig", ""),
            oncokb_level = ann.get("oncokb_level", ""),
            acmg_class   = acmg,
            amp_tier     = tier,
            in_ball_panel= gene in BALL_GENES,
            is_hotspot   = is_hotspot,
            qc_pass      = qcok,
            pop_af_pass  = pok,
            vaf_pass     = vok,
            variant_id   = variant.ID or "",
            cosmic_id    = ann.get("cosmic_id", ""),
        )


# ══════════════════════════════════════════════════════════════════════════════
# 5.  BATCH PROCESSOR
# ══════════════════════════════════════════════════════════════════════════════

class BatchAnalyzer:
    def __init__(self, vcf_dir: str, qc: dict = None, pop: dict = None,
                 max_files: int = 200):
        self.vcf_dir   = Path(vcf_dir)
        self.pipeline  = FilterPipeline(qc or {}, pop or {})
        self.max_files = max_files
        self.all_records  : List[VariantRecord]       = []
        self.sample_stats : Dict[str, SampleStats]    = {}
        self.errors       : List[str]                 = []

    # ── discover VCF files ────────────────────────────────────────────────────
    def _get_vcf_files(self) -> List[Path]:
        vcfs = sorted(
            [p for p in self.vcf_dir.rglob("*")
             if p.suffix in {".vcf", ".gz"} and
             (p.suffix == ".vcf" or p.name.endswith(".vcf.gz"))]
        )
        if len(vcfs) > self.max_files:
            log.warning("Found %d VCF files; capping at %d", len(vcfs), self.max_files)
            vcfs = vcfs[:self.max_files]
        return vcfs

    # ── process one VCF ───────────────────────────────────────────────────────
    def _process_file(self, vcf_path: Path) -> Tuple[List[VariantRecord], SampleStats]:
        sample_id = vcf_path.stem.replace(".vcf", "")
        stats     = SampleStats(sample_id=sample_id)
        records   : List[VariantRecord] = []

        try:
            reader = VCF(str(vcf_path))
            parser = AnnotationParser(reader)

            for variant in reader:
                stats.total_variants += 1
                try:
                    ann = parser.get_annotations(variant)
                    rec = self.pipeline.build_record(variant, ann, sample_id)

                    if rec.filter_pass:
                        stats.pass_filter += 1
                    if rec.qc_pass:
                        stats.qc_pass += 1
                    if rec.pop_af_pass:
                        stats.pop_af_pass += 1
                    if rec.vaf_pass:
                        stats.vaf_pass += 1
                    if rec.amp_tier == "Tier1":
                        stats.tier1 += 1
                    if rec.amp_tier == "Tier2":
                        stats.tier2 += 1
                    if rec.acmg_class == "Pathogenic":
                        stats.pathogenic += 1
                    if rec.acmg_class == "Likely_Pathogenic":
                        stats.likely_pathogenic += 1
                    if rec.acmg_class == "VUS":
                        stats.vus += 1
                    if rec.in_ball_panel:
                        stats.in_panel += 1

                    # ── apply full sequential filter ──────────────────────────
                    keep = (
                        rec.filter_pass
                        and rec.qc_pass
                        and rec.pop_af_pass
                        and rec.vaf_pass
                        and rec.amp_tier in {"Tier1", "Tier2"}
                        and rec.acmg_class in {"Pathogenic", "Likely_Pathogenic", "VUS"}
                        and rec.in_ball_panel
                    )
                    if keep:
                        stats.final_keep += 1
                        records.append(rec)

                except Exception as e:
                    log.debug("Variant skip in %s: %s", vcf_path.name, e)
            reader.close()

        except Exception as e:
            msg = f"ERROR processing {vcf_path.name}: {e}"
            log.error(msg)
            self.errors.append(msg)

        return records, stats

    # ── run batch ─────────────────────────────────────────────────────────────
    def run(self):
        vcf_files = self._get_vcf_files()
        log.info("Processing %d VCF file(s) …", len(vcf_files))

        iterable = (
            tqdm(vcf_files, desc="Analysing VCFs", unit="file")
            if HAS_TQDM else vcf_files
        )

        for vcf_path in iterable:
            records, stats = self._process_file(vcf_path)
            self.all_records.extend(records)
            self.sample_stats[stats.sample_id] = stats

        log.info(
            "Done. %d sample(s) → %d variants kept after all filters.",
            len(self.sample_stats), len(self.all_records)
        )

    # ── export TSV ───────────────────────────────────────────────────────────
    def to_dataframe(self) -> pd.DataFrame:
        if not self.all_records:
            return pd.DataFrame()
        rows = [vars(r) for r in self.all_records]
        df   = pd.DataFrame(rows)
        # sort: Tier1 > Tier2, then P > LP > VUS
        tier_order = {"Tier1": 0, "Tier2": 1}
        acmg_order = {"Pathogenic": 0, "Likely_Pathogenic": 1, "VUS": 2}
        df["_tier_key"] = df["amp_tier"].map(tier_order).fillna(9)
        df["_acmg_key"] = df["acmg_class"].map(acmg_order).fillna(9)
        df.sort_values(["_tier_key", "_acmg_key", "gene", "sample_id"],
                       inplace=True)
        df.drop(columns=["_tier_key", "_acmg_key"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    def save_tsv(self, path: str):
        df = self.to_dataframe()
        df.to_csv(path, sep="\t", index=False)
        log.info("TSV saved → %s  (%d rows)", path, len(df))


# ══════════════════════════════════════════════════════════════════════════════
# 6.  CHART HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _save_fig(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _chart_tier_pie(df: pd.DataFrame) -> io.BytesIO:
    counts = df["amp_tier"].value_counts().reindex(["Tier1", "Tier2"], fill_value=0)
    fig, ax = plt.subplots(figsize=(4, 4))
    wedge_colors = [PALETTE["tier1"], PALETTE["tier2"]]
    ax.pie(
        counts.values,
        labels=[f"Tier 1 (n={counts['Tier1']})", f"Tier 2 (n={counts['Tier2']})"],
        colors=wedge_colors,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 10},
    )
    ax.set_title("AMP Tier Distribution", fontsize=12, fontweight="bold")
    return _save_fig(fig)


def _chart_acmg_bar(df: pd.DataFrame) -> io.BytesIO:
    order  = ["Pathogenic", "Likely_Pathogenic", "VUS"]
    counts = df["acmg_class"].value_counts().reindex(order, fill_value=0)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(
        ["Pathogenic", "Likely\nPathogenic", "VUS"],
        counts.values,
        color=[PALETTE["p"], PALETTE["lp"], PALETTE["vus"]],
        edgecolor="white",
        linewidth=0.8,
    )
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                str(v), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Variant count")
    ax.set_title("ACMG Classification", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    return _save_fig(fig)


def _chart_top_genes(df: pd.DataFrame, top_n: int = 20) -> io.BytesIO:
    counts = df["gene"].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(7, max(3.5, top_n * 0.3)))
    ax.barh(counts.index[::-1], counts.values[::-1],
            color=PALETTE["header"], alpha=0.85)
    ax.set_xlabel("Number of variants")
    ax.set_title(f"Top {top_n} Mutated Genes", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(counts.values[::-1]):
        ax.text(v + 0.1, i, str(v), va="center", fontsize=8)
    return _save_fig(fig)


def _chart_vaf_hist(df: pd.DataFrame) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    vafs = df["vaf"].dropna()
    ax.hist(vafs, bins=40, color=PALETTE["header"], alpha=0.8, edgecolor="white")
    ax.axvline(0.05, color="red",    linestyle="--", linewidth=1, label="5% VAF")
    ax.axvline(0.50, color="orange", linestyle="--", linewidth=1, label="50% VAF")
    ax.set_xlabel("Variant Allele Frequency")
    ax.set_ylabel("Count")
    ax.set_title("Somatic VAF Distribution", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _save_fig(fig)


def _chart_consequence(df: pd.DataFrame) -> io.BytesIO:
    counts = df["consequence"].value_counts().head(12)
    fig, ax = plt.subplots(figsize=(7, max(3, len(counts) * 0.35)))
    ax.barh(counts.index[::-1], counts.values[::-1],
            color="#2980B9", alpha=0.85)
    ax.set_xlabel("Count")
    ax.set_title("Variant Consequence Types", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    return _save_fig(fig)


def _chart_sample_burden(stats: Dict[str, SampleStats]) -> io.BytesIO:
    items = sorted(stats.items(), key=lambda x: x[1].final_keep, reverse=True)
    items = items[:40]  # top 40 samples for readability
    labels = [s for s, _ in items]
    vals   = [v.final_keep for _, v in items]
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.35), 4))
    ax.bar(range(len(labels)), vals, color=PALETTE["header"], alpha=0.85)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_ylabel("Filtered variants")
    ax.set_title("Per-Sample Variant Burden (filtered)", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    return _save_fig(fig)


# ══════════════════════════════════════════════════════════════════════════════
# 7.  PDF REPORT GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

class PDFReportGenerator:
    """Builds a multi-section PDF report using ReportLab."""

    # ── style definitions ──────────────────────────────────────────────────────
    _HEADER_BLUE = rl_colors.HexColor(PALETTE["header"])
    _TIER1_RED   = rl_colors.HexColor(PALETTE["tier1"])
    _TIER2_ORG   = rl_colors.HexColor(PALETTE["tier2"])
    _P_PURPLE    = rl_colors.HexColor(PALETTE["p"])
    _LP_BLUE     = rl_colors.HexColor(PALETTE["lp"])
    _VUS_GRN     = rl_colors.HexColor(PALETTE["vus"])
    _ODD         = rl_colors.HexColor(PALETTE["row_odd"])

    def __init__(self, df: pd.DataFrame, stats: Dict[str, SampleStats],
                 output_path: str, errors: List[str] = None,
                 qc_params: dict = None, pop_params: dict = None):
        self.df      = df
        self.stats   = stats
        self.out     = output_path
        self.errors  = errors or []
        self.qc      = {**DEFAULT_QC,  **(qc_params  or {})}
        self.pop     = {**DEFAULT_POP, **(pop_params or {})}
        self.styles  = getSampleStyleSheet()
        self._add_styles()
        self.elements: list = []

    def _add_styles(self):
        ss = self.styles
        ss.add(ParagraphStyle("CoverTitle",
            parent=ss["Title"], fontSize=22, textColor=self._HEADER_BLUE,
            spaceAfter=6, alignment=TA_CENTER))
        ss.add(ParagraphStyle("CoverSub",
            parent=ss["Normal"], fontSize=11, textColor=rl_colors.grey,
            alignment=TA_CENTER, spaceAfter=4))
        ss.add(ParagraphStyle("SectionHead",
            parent=ss["Heading1"], fontSize=13, textColor=self._HEADER_BLUE,
            spaceBefore=12, spaceAfter=4, borderPad=(0,0,2,0)))
        ss.add(ParagraphStyle("SubHead",
            parent=ss["Heading2"], fontSize=10, textColor=self._HEADER_BLUE,
            spaceBefore=8, spaceAfter=3))
        ss.add(ParagraphStyle("BodySm",
            parent=ss["Normal"], fontSize=8, leading=11))
        ss.add(ParagraphStyle("BodyXSm",
            parent=ss["Normal"], fontSize=7, leading=9))
        ss.add(ParagraphStyle("TableCell",
            parent=ss["Normal"], fontSize=7, leading=9))
        ss.add(ParagraphStyle("BulletSm",
            parent=ss["Normal"], fontSize=8, leading=11,
            leftIndent=12, bulletIndent=0))

    # ── generic table style ────────────────────────────────────────────────────
    def _base_table_style(self, n_data_rows: int) -> TableStyle:
        cmds = [
            ("BACKGROUND",    (0, 0), (-1, 0),  self._HEADER_BLUE),
            ("TEXTCOLOR",     (0, 0), (-1, 0),  rl_colors.white),
            ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, 0),  7),
            ("FONTSIZE",      (0, 1), (-1, -1), 6.5),
            ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
            ("GRID",          (0, 0), (-1, -1), 0.3, rl_colors.lightgrey),
            ("ROWBACKGROUND", (0, 1), (-1, -1),
             [self._ODD, rl_colors.white] * (n_data_rows // 2 + 1)),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING",    (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ("LEFTPADDING",   (0, 0), (-1, -1), 3),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 3),
        ]
        return TableStyle(cmds)

    def _tier_colour(self, tier: str) -> rl_colors.Color:
        return {
            "Tier1": self._TIER1_RED,
            "Tier2": self._TIER2_ORG,
        }.get(tier, rl_colors.black)

    def _acmg_colour(self, cls: str) -> rl_colors.Color:
        return {
            "Pathogenic"      : self._P_PURPLE,
            "Likely_Pathogenic": self._LP_BLUE,
            "VUS"             : self._VUS_GRN,
        }.get(cls, rl_colors.black)

    # ════════════════════════════════════════════════════════════════════════
    # 7a. Cover page
    # ════════════════════════════════════════════════════════════════════════
    def _add_cover(self):
        E = self.elements
        E.append(Spacer(1, 2.5 * cm))
        E.append(Paragraph("B-ALL Tumour-Only Variant Analysis Report", self.styles["CoverTitle"]))
        E.append(Spacer(1, 0.4 * cm))
        E.append(Paragraph(
            "Somatic Variant Filtering · AMP Tier Classification · ACMG Pathogenicity · Leukemogenesis Panel",
            self.styles["CoverSub"]))
        E.append(HRFlowable(width="90%", thickness=1.5, color=self._HEADER_BLUE,
                            spaceAfter=12))

        total_samples = len(self.stats)
        total_vars    = sum(s.final_keep for s in self.stats.values())
        tier1_vars    = sum(1 for r in self.df.itertuples() if r.amp_tier == "Tier1") if len(self.df) else 0
        tier2_vars    = sum(1 for r in self.df.itertuples() if r.amp_tier == "Tier2") if len(self.df) else 0

        meta = [
            ["Report generated", datetime.now().strftime("%Y-%m-%d  %H:%M")],
            ["Cohort", "B-ALL (B-cell Acute Lymphoblastic Leukaemia)"],
            ["Analysis type", "Tumour-only somatic variant calling"],
            ["Samples analysed", str(total_samples)],
            ["Variants passing all filters", str(total_vars)],
            ["AMP Tier 1 variants", str(tier1_vars)],
            ["AMP Tier 2 variants", str(tier2_vars)],
        ]
        col_w = [5 * cm, 10 * cm]
        t = Table(meta, colWidths=col_w)
        t.setStyle(TableStyle([
            ("FONTNAME",  (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME",  (1, 0), (1, -1), "Helvetica"),
            ("FONTSIZE",  (0, 0), (-1,-1), 9),
            ("GRID",      (0, 0), (-1,-1), 0.3, rl_colors.lightgrey),
            ("BACKGROUND",(0, 0), (-1,-1), self._ODD),
            ("TOPPADDING",(0, 0), (-1,-1), 4),
            ("BOTTOMPADDING",(0,0),(-1,-1),4),
            ("LEFTPADDING",(0,0),(-1,-1),6),
        ]))
        E.append(t)
        E.append(Spacer(1, 0.6 * cm))
        E.append(HRFlowable(width="90%", thickness=0.5, color=rl_colors.grey))
        E.append(Spacer(1, 0.3 * cm))
        E.append(Paragraph(
            "<font size='7' color='grey'>Disclaimer: This report is intended for research and investigational use "
            "only.  Findings require validation and clinical correlation before therapeutic decisions.</font>",
            self.styles["BodyXSm"]))
        E.append(PageBreak())

    # ════════════════════════════════════════════════════════════════════════
    # 7b. Methods
    # ════════════════════════════════════════════════════════════════════════
    def _add_methods(self):
        E = self.elements
        E.append(Paragraph("Methods & Filtering Parameters", self.styles["SectionHead"]))
        E.append(HRFlowable(width="100%", thickness=0.5, color=self._HEADER_BLUE))

        rows = [
            ["Step", "Parameter", "Threshold", "Rationale"],
            ["1. FILTER field", "VCF FILTER", "PASS only",
             "Removes variants failing caller-internal QC"],
            ["2a. QC – Depth",    "DP",  f"≥ {self.qc['min_depth']} reads",
             "Ensures adequate coverage"],
            ["2b. QC – Alt reads","Alt reads", f"≥ {self.qc['min_alt_reads']}",
             "Removes low-evidence calls"],
            ["2c. QC – VAF",      "VAF", f"≥ {self.qc['min_vaf']*100:.0f} %",
             "Minimum allele fraction"],
            ["2d. QC – MQ",       "MQ",  f"≥ {self.qc['min_mq']}",
             "Mapping quality floor"],
            ["2e. QC – Strand bias","FS (Phred)", f"≤ {self.qc['max_sb_pvalue']}",
             "Fisher strand bias filter"],
            ["3. Pop. frequency", "gnomAD AF", f"≤ {self.pop['gnomad_af']*100:.0f} %",
             "Excludes common germline variants"],
            ["3. Pop. frequency", "1000G / ExAC / ESP", f"≤ {self.pop['kg_af']*100:.0f} %",
             "Multi-database germline check"],
            ["4. Somatic VAF",    "Tumour VAF", f"≥ {VAF_STANDARD*100:.0f} % (≥ {VAF_HOTSPOT*100:.0f} % hotspot)",
             "Clonal somatic threshold"],
            ["5. AMP Tier",       "AMP/ASCO/CAP 2017", "Tier 1 OR Tier 2",
             "Clinical significance (strong/potential)"],
            ["6. ACMG class",     "ClinVar / consequence", "P / LP / VUS",
             "Pathogenicity per ACMG/AMP guidelines"],
            ["7. Gene panel",     "B-ALL leukemogenesis panel",
             f"{len(BALL_GENES)} genes",
             "Leukemogenesis-relevant gene list"],
        ]
        col_w = [3.0*cm, 3.5*cm, 4.0*cm, 7.5*cm]
        t = Table(rows, colWidths=col_w, repeatRows=1)
        t.setStyle(self._base_table_style(len(rows) - 1))
        E.append(t)
        E.append(Spacer(1, 0.4*cm))
        E.append(Paragraph(
            f"<b>Gene panel</b> ({len(BALL_GENES)} genes): " +
            ", ".join(sorted(BALL_GENES)[:60]) + " … (full list in Supplementary Table)",
            self.styles["BodyXSm"]))
        E.append(PageBreak())

    # ════════════════════════════════════════════════════════════════════════
    # 7c. Cohort summary + charts
    # ════════════════════════════════════════════════════════════════════════
    def _add_cohort_summary(self):
        E = self.elements
        E.append(Paragraph("Cohort Summary", self.styles["SectionHead"]))
        E.append(HRFlowable(width="100%", thickness=0.5, color=self._HEADER_BLUE))

        df = self.df
        n_samples = len(self.stats)
        n_vars    = len(df)

        # --- summary table ---------------------------------------------------
        tier_counts = df["amp_tier"].value_counts().to_dict() if n_vars else {}
        acmg_counts = df["acmg_class"].value_counts().to_dict() if n_vars else {}
        rows = [
            ["Metric", "Count"],
            ["Samples analysed",             str(n_samples)],
            ["Variants (all filters passed)", str(n_vars)],
            ["AMP Tier 1",                   str(tier_counts.get("Tier1", 0))],
            ["AMP Tier 2",                   str(tier_counts.get("Tier2", 0))],
            ["Pathogenic (ACMG)",            str(acmg_counts.get("Pathogenic", 0))],
            ["Likely Pathogenic (ACMG)",     str(acmg_counts.get("Likely_Pathogenic", 0))],
            ["VUS (ACMG)",                   str(acmg_counts.get("VUS", 0))],
            ["Hotspot variants",             str(df["is_hotspot"].sum()) if n_vars else "0"],
            ["Unique genes affected",        str(df["gene"].nunique()) if n_vars else "0"],
        ]
        col_w = [9*cm, 4*cm]
        t = Table(rows, colWidths=col_w, repeatRows=1)
        t.setStyle(self._base_table_style(len(rows)-1))
        E.append(t)
        E.append(Spacer(1, 0.6*cm))

        if n_vars:
            # --- charts -------------------------------------------------------
            E.append(Paragraph("Distribution Plots", self.styles["SubHead"]))

            imgs = [
                _chart_tier_pie(df),
                _chart_acmg_bar(df),
                _chart_vaf_hist(df),
                _chart_consequence(df),
            ]
            # 2×2 grid
            img_objs = [Image(b, width=8*cm, height=6*cm) for b in imgs]
            grid = Table([[img_objs[0], img_objs[1]],
                          [img_objs[2], img_objs[3]]],
                         colWidths=[9*cm, 9*cm])
            grid.setStyle(TableStyle([("ALIGN", (0,0), (-1,-1), "CENTER"),
                                      ("VALIGN",(0,0), (-1,-1), "TOP")]))
            E.append(grid)
            E.append(Spacer(1, 0.4*cm))

            # gene burden chart
            E.append(Paragraph("Top Mutated Genes", self.styles["SubHead"]))
            E.append(Image(_chart_top_genes(df), width=16*cm, height=8*cm))
            E.append(Spacer(1, 0.4*cm))

            # sample burden
            E.append(Paragraph("Per-Sample Variant Burden", self.styles["SubHead"]))
            E.append(Image(_chart_sample_burden(self.stats), width=16*cm, height=5*cm))

        E.append(PageBreak())

    # ════════════════════════════════════════════════════════════════════════
    # 7d. Main variant table (Tier 1 + Tier 2)
    # ════════════════════════════════════════════════════════════════════════
    def _add_variant_table(self):
        E   = self.elements
        df  = self.df
        if df.empty:
            E.append(Paragraph("No variants passed the full filter pipeline.", self.styles["BodySm"]))
            E.append(PageBreak())
            return

        COLS = [
            ("Sample",      "sample_id",    2.5*cm),
            ("Gene",        "gene",         1.5*cm),
            ("Chr:Pos",     None,           2.0*cm),
            ("Ref>Alt",     None,           1.3*cm),
            ("HGVSp",       "hgvsp",        3.5*cm),
            ("HGVSc",       "hgvsc",        3.0*cm),
            ("Consequence", "consequence",  2.5*cm),
            ("VAF",         "vaf",          1.1*cm),
            ("DP",          "depth",        0.9*cm),
            ("gnomAD",      "gnomad_af",    1.3*cm),
            ("ClinVar",     "clinvar_sig",  2.5*cm),
            ("ACMG",        "acmg_class",   2.0*cm),
            ("AMP Tier",    "amp_tier",     1.5*cm),
        ]
        headers  = [c[0] for c in COLS]
        col_w    = [c[2] for c in COLS]

        for tier in ["Tier1", "Tier2"]:
            sub = df[df["amp_tier"] == tier]
            if sub.empty:
                continue
            E.append(Paragraph(
                f"AMP {tier} Variants  (n={len(sub)})", self.styles["SectionHead"]))
            E.append(HRFlowable(width="100%", thickness=0.5,
                                color=self._tier_colour(tier)))

            data = [headers]
            row_tier_cmds = []

            for idx, row in enumerate(sub.itertuples(), start=1):
                hgvsp = str(row.hgvsp)[:30] if row.hgvsp else ""
                hgvsc = str(row.hgvsc)[:28] if row.hgvsc else ""
                csq   = str(row.consequence).replace("_", " ")[:22]
                gnaf  = f"{row.gnomad_af:.4f}" if row.gnomad_af else "<0.001"
                clnsig_disp = str(row.clinvar_sig).replace("_", " ")[:22]

                data.append([
                    Paragraph(str(row.sample_id)[:20], self.styles["TableCell"]),
                    Paragraph(str(row.gene),            self.styles["TableCell"]),
                    Paragraph(f"{row.chrom}:{row.pos}",  self.styles["TableCell"]),
                    Paragraph(f"{row.ref}>{row.alt}",    self.styles["TableCell"]),
                    Paragraph(hgvsp,                    self.styles["TableCell"]),
                    Paragraph(hgvsc,                    self.styles["TableCell"]),
                    Paragraph(csq,                      self.styles["TableCell"]),
                    Paragraph(f"{row.vaf:.3f}",         self.styles["TableCell"]),
                    Paragraph(str(row.depth),           self.styles["TableCell"]),
                    Paragraph(gnaf,                     self.styles["TableCell"]),
                    Paragraph(clnsig_disp,              self.styles["TableCell"]),
                    Paragraph(str(row.acmg_class).replace("_", " "),
                                                        self.styles["TableCell"]),
                    Paragraph(str(row.amp_tier),        self.styles["TableCell"]),
                ])
                # colour ACMG & Tier cells
                acmg_col = self._acmg_colour(row.acmg_class)
                row_tier_cmds.append(
                    ("TEXTCOLOR", (11, idx), (11, idx), acmg_col))
                row_tier_cmds.append(
                    ("TEXTCOLOR", (12, idx), (12, idx), self._tier_colour(tier)))
                row_tier_cmds.append(
                    ("FONTNAME",  (11, idx), (12, idx), "Helvetica-Bold"))

            t = Table(data, colWidths=col_w, repeatRows=1)
            ts = self._base_table_style(len(data) - 1)
            for cmd in row_tier_cmds:
                ts.add(*cmd)
            t.setStyle(ts)
            E.append(t)
            E.append(Spacer(1, 0.4*cm))
            E.append(PageBreak())

    # ════════════════════════════════════════════════════════════════════════
    # 7e. Per-sample summary table
    # ════════════════════════════════════════════════════════════════════════
    def _add_per_sample_table(self):
        E    = self.elements
        stts = self.stats
        E.append(Paragraph("Per-Sample Filtering Summary", self.styles["SectionHead"]))
        E.append(HRFlowable(width="100%", thickness=0.5, color=self._HEADER_BLUE))

        headers = [
            "Sample", "Total\nvariants", "PASS\nfilter", "QC\npass",
            "Pop-AF\npass", "VAF\npass", "Tier 1", "Tier 2",
            "Pathogenic", "Likely\nPath.", "VUS", "Panel\ngenes", "KEPT"
        ]
        col_w = [3.5*cm] + [1.5*cm]*12

        data = [headers]
        for sid, s in sorted(stts.items()):
            data.append([
                Paragraph(sid[:22], self.styles["TableCell"]),
                str(s.total_variants),
                str(s.pass_filter),
                str(s.qc_pass),
                str(s.pop_af_pass),
                str(s.vaf_pass),
                str(s.tier1),
                str(s.tier2),
                str(s.pathogenic),
                str(s.likely_pathogenic),
                str(s.vus),
                str(s.in_panel),
                str(s.final_keep),
            ])

        t = Table(data, colWidths=col_w, repeatRows=1)
        ts = self._base_table_style(len(data) - 1)
        # highlight non-zero KEPT column
        for i in range(1, len(data)):
            kept_val = int(data[i][-1]) if str(data[i][-1]).isdigit() else 0
            if kept_val > 0:
                ts.add("BACKGROUND", (-1, i), (-1, i),
                       rl_colors.HexColor("#D5F5E3"))
        t.setStyle(ts)
        E.append(t)
        E.append(PageBreak())

    # ════════════════════════════════════════════════════════════════════════
    # 7f. Gene panel appendix
    # ════════════════════════════════════════════════════════════════════════
    def _add_gene_panel(self):
        E = self.elements
        E.append(Paragraph("Supplementary: B-ALL Leukemogenesis Gene Panel",
                           self.styles["SectionHead"]))
        E.append(HRFlowable(width="100%", thickness=0.5, color=self._HEADER_BLUE))
        genes = sorted(BALL_GENES)
        # 5 columns
        rows, row = [], []
        for i, g in enumerate(genes):
            row.append(g)
            if len(row) == 5:
                rows.append(row); row = []
        if row:
            row += [""] * (5 - len(row)); rows.append(row)

        t = Table(rows, colWidths=[3.6*cm]*5)
        t.setStyle(TableStyle([
            ("FONTSIZE",      (0,0), (-1,-1), 7.5),
            ("FONTNAME",      (0,0), (-1,-1), "Helvetica"),
            ("GRID",          (0,0), (-1,-1), 0.3, rl_colors.lightgrey),
            ("ROWBACKGROUND", (0,0), (-1,-1),
             [self._ODD, rl_colors.white] * (len(rows)//2+1)),
            ("TOPPADDING",    (0,0), (-1,-1), 2),
            ("BOTTOMPADDING", (0,0), (-1,-1), 2),
        ]))
        E.append(t)
        E.append(Spacer(1, 0.4*cm))

        # errors
        if self.errors:
            E.append(Paragraph("Processing Errors / Warnings", self.styles["SubHead"]))
            for err in self.errors:
                E.append(Paragraph(f"• {err}", self.styles["BodyXSm"]))

    # ════════════════════════════════════════════════════════════════════════
    # 7g. Build & save
    # ════════════════════════════════════════════════════════════════════════
    def generate(self):
        doc = SimpleDocTemplate(
            self.out,
            pagesize=landscape(A4),
            leftMargin=1.5*cm, rightMargin=1.5*cm,
            topMargin=1.8*cm,  bottomMargin=1.8*cm,
            title="B-ALL Tumour-Only Variant Analysis Report",
            author="ball_vcf_analyzer.py",
        )

        self._add_cover()
        self._add_methods()
        self._add_cohort_summary()
        self._add_variant_table()
        self._add_per_sample_table()
        self._add_gene_panel()

        def _footer(canvas, doc):
            canvas.saveState()
            canvas.setFont("Helvetica", 7)
            canvas.setFillColor(rl_colors.grey)
            canvas.drawString(1.5*cm, 0.8*cm,
                "B-ALL Tumour-Only Variant Report  |  For Research Use Only")
            canvas.drawRightString(
                landscape(A4)[0] - 1.5*cm, 0.8*cm,
                f"Page {doc.page}  |  {datetime.now().strftime('%Y-%m-%d')}")
            canvas.restoreState()

        doc.build(self.elements, onFirstPage=_footer, onLaterPages=_footer)
        log.info("PDF report saved → %s", self.out)


# ══════════════════════════════════════════════════════════════════════════════
# 8.  UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _empty_ann() -> dict:
    return dict(gene="", transcript="", consequence="", hgvsc="", hgvsp="",
                exon="", gnomad_af=0.0, kg_af=0.0, exac_af=0.0, esp_af=0.0,
                clinvar_sig="", oncokb_level="", cosmic_id="")


def _float(v) -> float:
    if v is None:
        return 0.0
    try:
        return float(v)
    except (ValueError, TypeError):
        return 0.0


def _int(v) -> int:
    if v is None:
        return 0
    try:
        return int(v)
    except (ValueError, TypeError):
        return 0


def _fmt_int(variant, key: str) -> int:
    """Read integer FORMAT field for first sample."""
    try:
        val = variant.format(key)
        if val is not None and len(val) > 0:
            v = val[0]
            if hasattr(v, "__iter__"):
                v = v[0]
            return int(v)
    except Exception:
        pass
    return 0


def _fmt_float(variant, key: str) -> float:
    """Read float FORMAT field for first sample."""
    try:
        val = variant.format(key)
        if val is not None and len(val) > 0:
            v = val[0]
            if hasattr(v, "__iter__"):
                v = v[0]
            return float(v)
    except Exception:
        pass
    return 0.0


def _get_vaf(variant) -> Tuple[float, int]:
    """
    Extract VAF and alt read count for first sample.
    Tries (in order): FORMAT AF, FORMAT AD, FORMAT AO/RO, INFO AF.
    """
    # FORMAT AF (Mutect2, DeepVariant, Strelka2)
    af = _fmt_float(variant, "AF")
    if 0 < af <= 1:
        ad = variant.format("AD")
        alt_reads = 0
        if ad is not None and len(ad) > 0:
            row = ad[0]
            if hasattr(row, "__len__") and len(row) >= 2:
                alt_reads = int(row[1])
            else:
                alt_reads = int(row)
        if alt_reads == 0:
            dp = _fmt_int(variant, "DP") or 1
            alt_reads = max(1, int(round(af * dp)))
        return af, alt_reads

    # FORMAT AD  (GATK HaplotypeCaller, Mutect2 AD)
    ad = variant.format("AD")
    if ad is not None and len(ad) > 0:
        row = ad[0]
        if hasattr(row, "__len__") and len(row) >= 2:
            ref_c = int(row[0]); alt_c = int(row[1])
            total = ref_c + alt_c
            if total > 0:
                return alt_c / total, alt_c

    # FORMAT AO / RO (FreeBayes)
    ao = _fmt_int(variant, "AO")
    ro = _fmt_int(variant, "RO")
    if ao > 0:
        total = ao + ro
        return (ao / total if total > 0 else 0.0), ao

    # INFO AF fallback
    info_af = _float(variant.INFO.get("AF") or variant.INFO.get("TVAF") or
                     variant.INFO.get("tumor_af"))
    if 0 < info_af <= 1:
        dp = _fmt_int(variant, "DP") or _int(variant.INFO.get("DP")) or 1
        return info_af, max(1, int(round(info_af * dp)))

    return 0.0, 0


def _consequence_severity(csq: str) -> int:
    """Lower = more severe."""
    table = {
        "transcript_ablation": 1, "splice_acceptor_variant": 2,
        "splice_donor_variant": 3, "stop_gained": 4, "frameshift_variant": 5,
        "stop_lost": 6, "start_lost": 7, "inframe_insertion": 8,
        "inframe_deletion": 9, "missense_variant": 10,
        "protein_altering_variant": 11, "splice_region_variant": 12,
        "synonymous_variant": 20, "intron_variant": 25,
        "intergenic_variant": 30,
    }
    return table.get(csq.split("&")[0].lower(), 99)


# ══════════════════════════════════════════════════════════════════════════════
# 9.  CLI
# ══════════════════════════════════════════════════════════════════════════════

def _load_yaml_config(path: str) -> dict:
    try:
        import yaml
        with open(path) as fh:
            return yaml.safe_load(fh) or {}
    except ImportError:
        log.warning("PyYAML not installed; ignoring config file.")
    except Exception as e:
        log.warning("Could not load config %s: %s", path, e)
    return {}


def parse_args():
    p = argparse.ArgumentParser(
        description="B-ALL Tumour-Only VCF Batch Analyser — produces a PDF report.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--vcf-dir",   required=True,
                   help="Directory containing annotated VCF (or VCF.gz) files.")
    p.add_argument("--output",    default="BALL_variant_report.pdf",
                   help="Output PDF report path.")
    p.add_argument("--tsv",       default="",
                   help="Optional path to export filtered variants as TSV.")
    p.add_argument("--config",    default="",
                   help="Optional YAML config file (overrides defaults).")
    p.add_argument("--max-files", type=int, default=200,
                   help="Maximum VCF files to process.")
    # QC overrides
    p.add_argument("--min-dp",   type=int,   default=None, help="Min read depth.")
    p.add_argument("--min-vaf",  type=float, default=None, help="Min VAF (0–1).")
    p.add_argument("--min-alt",  type=int,   default=None, help="Min alt reads.")
    p.add_argument("--max-af",   type=float, default=None,
                   help="Max population AF (applied to all pop databases).")
    p.add_argument("--verbose",  action="store_true", help="Enable debug logging.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # ── load config ───────────────────────────────────────────────────────────
    cfg = _load_yaml_config(args.config) if args.config else {}
    qc_cfg  = cfg.get("qc", {})
    pop_cfg = cfg.get("population", {})

    # CLI overrides
    if args.min_dp  is not None: qc_cfg["min_depth"]    = args.min_dp
    if args.min_vaf is not None: qc_cfg["min_vaf"]      = args.min_vaf
    if args.min_alt is not None: qc_cfg["min_alt_reads"] = args.min_alt
    if args.max_af  is not None:
        for k in ["gnomad_af", "kg_af", "exac_af", "esp_af"]:
            pop_cfg[k] = args.max_af

    # ── run ───────────────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("B-ALL Tumour-Only VCF Batch Analyser")
    log.info("VCF directory : %s", args.vcf_dir)
    log.info("Output PDF    : %s", args.output)
    log.info("=" * 60)

    analyzer = BatchAnalyzer(
        vcf_dir   = args.vcf_dir,
        qc        = qc_cfg,
        pop       = pop_cfg,
        max_files = args.max_files,
    )
    analyzer.run()

    df = analyzer.to_dataframe()

    if args.tsv:
        analyzer.save_tsv(args.tsv)

    # ── PDF ───────────────────────────────────────────────────────────────────
    reporter = PDFReportGenerator(
        df          = df,
        stats       = analyzer.sample_stats,
        output_path = args.output,
        errors      = analyzer.errors,
        qc_params   = {**DEFAULT_QC, **qc_cfg},
        pop_params  = {**DEFAULT_POP, **pop_cfg},
    )
    reporter.generate()

    log.info("All done.")


if __name__ == "__main__":
    main()
