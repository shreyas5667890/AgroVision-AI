"""Tests for Soil Test Report PDF extraction, chemical formula parsing, and range validation removal."""

from __future__ import annotations

import fitz  # PyMuPDF
import pytest

from ml.soil_pdf_service import SoilReportExtractor, get_soil_extractor


def create_agrovision_soil_report_pdf() -> bytes:
    """Create the exact AgroVision soil report with chemical formulas and dilution ratios."""
    doc = fitz.open()
    page = doc.new_page()

    text = """
    AGROVISION AGRICULTURAL TESTING LAB
    COMPREHENSIVE SOIL HEALTH CARD
    
    Sample ID: AGRO-2026-001
    Farmer: Aniket Shinde
    Location: Nashik District, Maharashtra
    
    TEST RESULTS:
    Available Nitrogen (N) = 90.0 kg/ha
    Available Phosphorus (P2O5) = 42.0 kg/ha
    Available Potassium (K2O) = 43.0 kg/ha
    pH (1:2.5) = 6.50
    Organic Carbon = 10.27 g/kg
    Organic Matter = 1.77 %
    Electrical Conductivity (EC 1:2) = 0.431 dS/m
    Soil Moisture = 29.4 %
    Soil Temperature = 20.4 °C
    """
    page.insert_text((50, 80), text, fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def create_table_soil_report_pdf() -> bytes:
    """Create a table-based Soil Health Card with P2O5, K2O, and 1:2.5 ratios."""
    doc = fitz.open()
    page = doc.new_page()

    # Create table text with clear tab/bar delimited layout
    text = """
    SOIL TEST REPORT (TABLE FORMAT)
    
    Sr | Parameter | Method | Result | Unit | Interpretation
    1 | Available Nitrogen (N) | Alkaline Permanganate | 90.0 | kg/ha | Medium
    2 | Available Phosphorus (P2O5) | Olsen's Method | 42.0 | kg/ha | Medium
    3 | Available Potassium (K2O) | Flame Photometer | 43.0 | kg/ha | Low
    4 | Soil Reaction / pH (1:2.5) | pH meter (1:2.5) | 6.50 | - | Neutral
    5 | Organic Carbon (OC) | Walkley & Black | 10.27 | g/kg | High
    6 | Organic Matter (OM) | Calculated | 1.77 | % | Normal
    7 | Electrical Conductivity (EC) | Conductivity meter (1:2) | 0.431 | dS/m | Normal
    """
    page.insert_text((50, 80), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def create_out_of_standard_range_pdf() -> bytes:
    """Create a report with values outside traditional agricultural standard ranges."""
    doc = fitz.open()
    page = doc.new_page()

    text = """
    SPECIAL SOIL TEST REPORT (EXTREME / SPECIAL SOIL)
    Available Nitrogen (N) : 180.0 kg/ha
    Available Phosphorus (P2O5) : 2.0 kg/ha
    Available Potassium (K2O) : 2.0 kg/ha
    pH (1:2.5) : 3.20
    Organic Carbon : 1.50 g/kg
    Electrical Conductivity (EC) : 0.020 dS/m
    """
    page.insert_text((50, 80), text, fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def create_missing_nutrients_pdf() -> bytes:
    """Create a PDF with missing N and P parameters."""
    doc = fitz.open()
    page = doc.new_page()

    text = """
    PARTIAL SOIL REPORT
    Available Potassium (K): 45 kg/ha
    pH: 6.8
    Organic Carbon: 8.5 g/kg
    """
    page.insert_text((50, 80), text, fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_agrovision_soil_report_exact_extraction():
    """Verify that P2O5, K2O, and (1:2.5) do NOT produce false extractions of 2 or 1."""
    extractor = get_soil_extractor()
    pdf_bytes = create_agrovision_soil_report_pdf()

    result = extractor.extract_from_pdf(pdf_bytes)
    assert result["success"] is True
    assert result["is_valid"] is True
    assert result["missing_critical_fields"] == []

    soil = result["extracted_soil_data"]
    # Must NOT extract 2 from P2O5, 2 from K2O, or 1 from (1:2.5)
    assert soil["N"] == 90.0
    assert soil["P"] == 42.0
    assert soil["K"] == 43.0
    assert soil["ph"] == 6.50
    assert soil["organic_carbon_g_kg"] == 10.27
    assert soil["organic_matter_pct"] == 1.77
    assert soil["electrical_conductivity_dS_m"] == 0.431

    # Must NOT generate "outside standard range" warnings
    assert not any("outside standard range" in w for w in result["warnings"])


def test_table_soil_report_extraction():
    """Verify table extraction extracts actual result column and not chemical formulas."""
    extractor = get_soil_extractor()
    pdf_bytes = create_table_soil_report_pdf()

    result = extractor.extract_from_pdf(pdf_bytes)
    assert result["success"] is True
    assert result["is_valid"] is True

    soil = result["extracted_soil_data"]
    assert soil["N"] == 90.0
    assert soil["P"] == 42.0
    assert soil["K"] == 43.0
    assert soil["ph"] == 6.50
    assert soil["organic_carbon_g_kg"] == 10.27
    assert soil["organic_matter_pct"] == 1.77
    assert soil["electrical_conductivity_dS_m"] == 0.431


def test_out_of_standard_range_values_are_accepted():
    """Verify values like P=2.0, K=2.0, pH=3.20 are NOT rejected due to predefined ranges."""
    extractor = get_soil_extractor()
    pdf_bytes = create_out_of_standard_range_pdf()

    result = extractor.extract_from_pdf(pdf_bytes)
    assert result["success"] is True
    assert result["is_valid"] is True

    soil = result["extracted_soil_data"]
    # Verify exact extracted values
    assert soil["N"] == 180.0
    assert soil["P"] == 2.0
    assert soil["K"] == 2.0
    assert soil["ph"] == 3.20
    assert soil["organic_carbon_g_kg"] == 1.50
    assert soil["electrical_conductivity_dS_m"] == 0.020

    # Ensure no range warning/rejection was generated
    assert not any("outside standard range" in w for w in result["warnings"])


def test_missing_critical_fields_validation():
    """Verify missing essential nutrient fields are reported without random guessing."""
    extractor = get_soil_extractor()
    pdf_bytes = create_missing_nutrients_pdf()

    result = extractor.extract_from_pdf(pdf_bytes)
    assert result["success"] is True
    assert result["is_valid"] is False
    assert any("Nitrogen" in field for field in result["missing_critical_fields"])
    assert any("Phosphorus" in field for field in result["missing_critical_fields"])
