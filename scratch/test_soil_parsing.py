import re

PARAMETER_ALIASES = {
    "N": [
        r"available\s+nitrogen",
        r"avail\.?\s*n",
        r"total\s+nitrogen",
        r"nitrogen",
        r"\bn\b",
    ],
    "P": [
        r"available\s+phosphorus",
        r"avail\.?\s*p",
        r"available\s+phosphate",
        r"phosphorus",
        r"phosphate",
        r"\bp\b",
    ],
    "K": [
        r"available\s+potassium",
        r"avail\.?\s*k",
        r"available\s+potash",
        r"potassium",
        r"potash",
        r"\bk\b",
    ],
    "ph": [
        r"soil\s*reaction",
        r"soil\s*ph",
        r"reaction\s*\(?ph\)?",
        r"\bph\b",
    ],
    "organic_carbon_g_kg": [
        r"organic\s+carbon",
        r"soil\s+organic\s+carbon",
        r"soc\b",
        r"o\.?c\.?",
    ],
    "organic_matter_pct": [
        r"organic\s+matter",
        r"som\b",
        r"o\.?m\.?",
    ],
    "electrical_conductivity_dS_m": [
        r"electrical\s+conductivity",
        r"conductivity",
        r"soluble\s+salts",
        r"salinity",
        r"e\.?c\.?",
    ],
    "soil_moisture_pct": [
        r"soil\s+moisture",
        r"moisture\s+content",
        r"moisture",
    ],
    "soil_temperature_c": [
        r"soil\s+temperature",
        r"soil\s+temp",
    ],
}

IGNORED_TOKENS = {
    "low", "medium", "high", "normal", "deficient", "sufficient",
    "neutral", "alkaline", "acidic", "moderately", "very", "saline",
    "non-saline", "toxic", "adequate", "critical", "-", "--", "nil", "na", "n/a"
}

def sanitize_text(text: str) -> str:
    cleaned = text
    cleaned = re.sub(r"[\(\[\{]\s*\d+\s*:\s*\d+(?:\.\d+)?(?:\s+[a-zA-Z]+)?\s*[\)\]\}]", " ", cleaned)
    cleaned = re.sub(r"\b\d+\s*:\s*\d+(?:\.\d+)?\b", " ", cleaned)
    cleaned = re.sub(r"\(\s*(?:P2O5|K2O|NO3-N|NH4-N|CaCl2|H2O|N|P|K|OC|OM|EC|SOC|SOM)\s*\)", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bP2O5\b", "Phosphate", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bK2O\b", "Potash", cleaned, flags=re.IGNORECASE)
    return cleaned

def extract_from_table(tables):
    extracted = {}
    for table in tables:
        for row in table:
            if not row or len(row) < 2:
                continue
            cleaned_cells = [str(c).strip() if c is not None else "" for c in row]
            
            for param, alias_list in PARAMETER_ALIASES.items():
                if param in extracted:
                    continue
                for alias in alias_list:
                    matched_idx = -1
                    for idx, cell in enumerate(cleaned_cells):
                        cell_clean = sanitize_text(cell)
                        if re.search(r"\b" + alias + r"\b", cell_clean, re.IGNORECASE):
                            matched_idx = idx
                            break
                    if matched_idx != -1:
                        # Scan cells strictly following the label cell
                        for cand in cleaned_cells[matched_idx + 1:]:
                            cand_s = sanitize_text(cand).strip()
                            if not cand_s or cand_s.lower() in IGNORED_TOKENS:
                                continue
                            if any(m in cand_s.lower() for m in ["meter", "method", "flame", "permanganate", "walkley", "calculated", "suspension", "chromic"]):
                                continue
                            num_m = re.search(r"([0-9]+(?:\.[0-9]+)?)", cand_s)
                            if num_m:
                                try:
                                    val = float(num_m.group(1))
                                    extracted[param] = {
                                        "value": val,
                                        "unit": None,
                                        "source": f"{cleaned_cells[matched_idx]} -> {cand}"
                                    }
                                    break
                                except ValueError:
                                    pass
                    if param in extracted:
                        break
    return extracted

def extract_from_lines(lines):
    extracted = {}
    for raw_line in lines:
        sanitized = sanitize_text(raw_line)
        for param, alias_list in PARAMETER_ALIASES.items():
            if param in extracted:
                continue
            for alias in alias_list:
                if not re.search(r"\b" + alias + r"\b", sanitized, re.IGNORECASE):
                    continue
                
                # Check delimiter split
                found = False
                for d in [":", "=", "|"]:
                    if d in sanitized:
                        parts = sanitized.split(d, 1)
                        if re.search(r"\b" + alias + r"\b", parts[0], re.IGNORECASE):
                            num_m = re.search(r"([0-9]+(?:\.[0-9]+)?)", parts[1])
                            if num_m:
                                val = float(num_m.group(1))
                                extracted[param] = {"value": val, "source": raw_line}
                                found = True
                                break
                if found:
                    break
                
                # Standalone pattern
                m = re.search(r"\b" + alias + r"\b[\s\:\-\=\|]+([0-9]+(?:\.[0-9]+)?)", sanitized, re.IGNORECASE)
                if m:
                    val = float(m.group(1))
                    extracted[param] = {"value": val, "source": raw_line}
                    break
    return extracted

sample_tables = [[
    ["1", "Available Nitrogen (N)", "Alkaline Permanganate", "90.0", "kg/ha", "Medium"],
    ["2", "Available Phosphorus (P2O5)", "Olsen's Method", "42.0", "kg/ha", "Medium"],
    ["3", "Available Potassium (K2O)", "Flame Photometer", "43.0", "kg/ha", "Low"],
    ["4", "Soil Reaction / pH (1:2.5)", "pH meter (1:2.5)", "6.50", "-", "Neutral"],
    ["5", "Organic Carbon (OC)", "Walkley & Black", "10.27", "g/kg", "High"],
    ["6", "Organic Matter (OM)", "Calculated", "1.77", "%", "Normal"],
    ["7", "Electrical Conductivity (EC)", "Conductivity meter (1:2)", "0.431", "dS/m", "Normal"],
]]

res_tab = extract_from_table(sample_tables)
print("=== TABLE EXTRACTION ===")
for k, v in res_tab.items():
    print(f"{k}: {v['value']}")

sample_text_lines = [
    "Available Nitrogen (N) : 90.0 kg/ha",
    "Available Phosphorus (P2O5) = 42.0 kg/ha",
    "Available Potassium (K2O) : 43.0 kg/ha",
    "pH (1:2.5) : 6.50",
    "Organic Carbon (SOC) : 10.27 g/kg",
    "Organic Matter (SOM) : 1.77 %",
    "Electrical Conductivity (EC 1:2) : 0.431 dS/m",
]

res_lines = extract_from_lines(sample_text_lines)
print("\n=== TEXT LINES EXTRACTION ===")
for k, v in res_lines.items():
    print(f"{k}: {v['value']}")
