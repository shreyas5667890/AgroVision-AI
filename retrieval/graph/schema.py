"""
Agricultural Knowledge Graph Schema Definitions.

Defines canonical node labels, relationship types, property schemas,
and Neo4j constraint and index creation statements.
"""

from __future__ import annotations

from typing import Any

# ============================================================================
# Canonical Node Labels
# ============================================================================
LABEL_CROP = "Crop"
LABEL_DISEASE = "Disease"
LABEL_PATHOGEN = "Pathogen"
LABEL_SYMPTOM = "Symptom"
LABEL_TREATMENT = "Treatment"
LABEL_CHEMICAL = "Chemical"
LABEL_BIOCONTROL = "BiologicalControl"
LABEL_PREVENTION = "Prevention"
LABEL_SOIL = "Soil"
LABEL_CLIMATE = "Climate"
LABEL_REGION = "Region"
LABEL_GROWTH_STAGE = "GrowthStage"

ALL_LABELS = [
    LABEL_CROP,
    LABEL_DISEASE,
    LABEL_PATHOGEN,
    LABEL_SYMPTOM,
    LABEL_TREATMENT,
    LABEL_CHEMICAL,
    LABEL_BIOCONTROL,
    LABEL_PREVENTION,
    LABEL_SOIL,
    LABEL_CLIMATE,
    LABEL_REGION,
    LABEL_GROWTH_STAGE,
]

# ============================================================================
# Canonical Relationship Types
# ============================================================================
REL_HAS_DISEASE = "HAS_DISEASE"             # (Crop) -> (Disease)
REL_CAUSED_BY = "CAUSED_BY"                 # (Disease) -> (Pathogen)
REL_HAS_SYMPTOM = "HAS_SYMPTOM"             # (Disease) -> (Symptom)
REL_FAVORED_BY = "FAVORED_BY"               # (Disease) -> (Climate)
REL_TREATED_WITH = "TREATED_WITH"           # (Disease) -> (Treatment)
REL_USES_CHEMICAL = "USES_CHEMICAL"         # (Treatment) -> (Chemical)
REL_USES_BIOCONTROL = "USES_BIOCONTROL"     # (Treatment) -> (BiologicalControl)
REL_PREVENTED_BY = "PREVENTED_BY"           # (Disease) -> (Prevention)
REL_GROWS_IN = "GROWS_IN"                   # (Crop) -> (Soil)
REL_SUITABLE_FOR = "SUITABLE_FOR"           # (Crop) -> (Climate)
REL_GROWN_IN = "GROWN_IN"                   # (Crop) -> (Region)
REL_OCCURS_AT_STAGE = "OCCURS_AT_STAGE"     # (Disease) -> (GrowthStage)

ALL_RELATIONSHIPS = [
    REL_HAS_DISEASE,
    REL_CAUSED_BY,
    REL_HAS_SYMPTOM,
    REL_FAVORED_BY,
    REL_TREATED_WITH,
    REL_USES_CHEMICAL,
    REL_USES_BIOCONTROL,
    REL_PREVENTED_BY,
    REL_GROWS_IN,
    REL_SUITABLE_FOR,
    REL_GROWN_IN,
    REL_OCCURS_AT_STAGE,
]

# ============================================================================
# Neo4j Constraints (Uniqueness on Canonical Identifiers)
# ============================================================================
CONSTRAINTS: list[dict[str, str]] = [
    {
        "name": "constraint_crop_id",
        "label": LABEL_CROP,
        "property": "id",
        "cypher": f"CREATE CONSTRAINT constraint_crop_id IF NOT EXISTS FOR (c:{LABEL_CROP}) REQUIRE c.id IS UNIQUE",
    },
    {
        "name": "constraint_disease_id",
        "label": LABEL_DISEASE,
        "property": "id",
        "cypher": f"CREATE CONSTRAINT constraint_disease_id IF NOT EXISTS FOR (d:{LABEL_DISEASE}) REQUIRE d.id IS UNIQUE",
    },
    {
        "name": "constraint_pathogen_id",
        "label": LABEL_PATHOGEN,
        "property": "id",
        "cypher": f"CREATE CONSTRAINT constraint_pathogen_id IF NOT EXISTS FOR (p:{LABEL_PATHOGEN}) REQUIRE p.id IS UNIQUE",
    },
    {
        "name": "constraint_symptom_id",
        "label": LABEL_SYMPTOM,
        "property": "id",
        "cypher": f"CREATE CONSTRAINT constraint_symptom_id IF NOT EXISTS FOR (s:{LABEL_SYMPTOM}) REQUIRE s.id IS UNIQUE",
    },
    {
        "name": "constraint_treatment_id",
        "label": LABEL_TREATMENT,
        "property": "id",
        "cypher": f"CREATE CONSTRAINT constraint_treatment_id IF NOT EXISTS FOR (t:{LABEL_TREATMENT}) REQUIRE t.id IS UNIQUE",
    },
    {
        "name": "constraint_chemical_id",
        "label": LABEL_CHEMICAL,
        "property": "id",
        "cypher": f"CREATE CONSTRAINT constraint_chemical_id IF NOT EXISTS FOR (ch:{LABEL_CHEMICAL}) REQUIRE ch.id IS UNIQUE",
    },
    {
        "name": "constraint_biocontrol_id",
        "label": LABEL_BIOCONTROL,
        "property": "id",
        "cypher": f"CREATE CONSTRAINT constraint_biocontrol_id IF NOT EXISTS FOR (b:{LABEL_BIOCONTROL}) REQUIRE b.id IS UNIQUE",
    },
    {
        "name": "constraint_prevention_id",
        "label": LABEL_PREVENTION,
        "property": "id",
        "cypher": f"CREATE CONSTRAINT constraint_prevention_id IF NOT EXISTS FOR (pr:{LABEL_PREVENTION}) REQUIRE pr.id IS UNIQUE",
    },
    {
        "name": "constraint_soil_id",
        "label": LABEL_SOIL,
        "property": "id",
        "cypher": f"CREATE CONSTRAINT constraint_soil_id IF NOT EXISTS FOR (so:{LABEL_SOIL}) REQUIRE so.id IS UNIQUE",
    },
    {
        "name": "constraint_climate_id",
        "label": LABEL_CLIMATE,
        "property": "id",
        "cypher": f"CREATE CONSTRAINT constraint_climate_id IF NOT EXISTS FOR (cl:{LABEL_CLIMATE}) REQUIRE cl.id IS UNIQUE",
    },
]

# ============================================================================
# Neo4j Indexes (Fast Lookups by Display Name / Canonical Name)
# ============================================================================
INDEXES: list[dict[str, str]] = [
    {
        "name": "index_crop_name",
        "label": LABEL_CROP,
        "property": "name",
        "cypher": f"CREATE INDEX index_crop_name IF NOT EXISTS FOR (c:{LABEL_CROP}) ON (c.name)",
    },
    {
        "name": "index_disease_name",
        "label": LABEL_DISEASE,
        "property": "name",
        "cypher": f"CREATE INDEX index_disease_name IF NOT EXISTS FOR (d:{LABEL_DISEASE}) ON (d.name)",
    },
    {
        "name": "index_pathogen_name",
        "label": LABEL_PATHOGEN,
        "property": "name",
        "cypher": f"CREATE INDEX index_pathogen_name IF NOT EXISTS FOR (p:{LABEL_PATHOGEN}) ON (p.name)",
    },
]


def get_schema_summary() -> dict[str, Any]:
    """Return structured schema specification."""
    return {
        "node_labels": ALL_LABELS,
        "relationship_types": ALL_RELATIONSHIPS,
        "constraints": [c["name"] for c in CONSTRAINTS],
        "indexes": [idx["name"] for idx in INDEXES],
    }
