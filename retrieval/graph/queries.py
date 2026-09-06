"""
Centralized Parameterized Cypher Queries for Graph RAG.

All queries use parameter substitution ($crop, $disease, etc.) to guarantee
SQL/Cypher injection safety and clean maintenance.
"""

from __future__ import annotations

# 1. Crop -> HAS_DISEASE -> Disease
Q_CROP_DISEASE = """
MATCH (c:Crop)-[r:HAS_DISEASE]->(d:Disease)
WHERE toLower(c.name) = toLower($crop)
  AND ($disease IS NULL OR toLower(d.name) CONTAINS toLower($disease) OR toLower($disease) CONTAINS toLower(d.name))
RETURN
    c.name AS crop,
    d.name AS disease,
    type(r) AS rel_type,
    r.document_id AS document_id,
    r.source AS source,
    r.page AS page,
    r.organization AS organization,
    r.evidence AS raw_evidence
"""

# 2. Disease -> CAUSED_BY -> Pathogen
Q_DISEASE_PATHOGEN = """
MATCH (d:Disease)-[r:CAUSED_BY]->(p:Pathogen)
WHERE toLower(d.name) CONTAINS toLower($disease) OR toLower($disease) CONTAINS toLower(d.name)
RETURN
    d.name AS disease,
    p.name AS pathogen,
    p.scientific_name AS scientific_name,
    p.type AS pathogen_type,
    type(r) AS rel_type,
    r.document_id AS document_id,
    r.source AS source,
    r.page AS page,
    r.organization AS organization,
    r.evidence AS raw_evidence
"""

# 3. Disease -> HAS_SYMPTOM -> Symptom
Q_DISEASE_SYMPTOM = """
MATCH (d:Disease)-[r:HAS_SYMPTOM]->(s:Symptom)
WHERE toLower(d.name) CONTAINS toLower($disease) OR toLower($disease) CONTAINS toLower(d.name)
RETURN
    d.name AS disease,
    s.description AS symptom,
    type(r) AS rel_type,
    r.document_id AS document_id,
    r.source AS source,
    r.page AS page,
    r.organization AS organization,
    r.evidence AS raw_evidence
"""

# 4. Disease -> TREATED_WITH -> Treatment (+ Chemical / Biocontrol)
Q_DISEASE_TREATMENT = """
MATCH (d:Disease)-[r:TREATED_WITH]->(t:Treatment)
WHERE toLower(d.name) CONTAINS toLower($disease) OR toLower($disease) CONTAINS toLower(d.name)
OPTIONAL MATCH (t)-[r_chem:USES_CHEMICAL]->(c:Chemical)
OPTIONAL MATCH (t)-[r_bio:USES_BIOCONTROL]->(b:BiologicalControl)
RETURN
    d.name AS disease,
    t.name AS treatment,
    t.description AS treatment_desc,
    type(r) AS rel_type,
    r.document_id AS document_id,
    r.source AS source,
    r.page AS page,
    r.organization AS organization,
    r.evidence AS raw_evidence,
    c.name AS chemical_name,
    c.dosage AS chemical_dosage,
    r_chem.document_id AS chem_doc_id,
    r_chem.source AS chem_source,
    r_chem.page AS chem_page,
    r_chem.organization AS chem_org,
    r_chem.evidence AS chem_evidence,
    b.name AS biocontrol_name,
    r_bio.document_id AS bio_doc_id,
    r_bio.source AS bio_source,
    r_bio.page AS bio_page,
    r_bio.organization AS bio_org,
    r_bio.evidence AS bio_evidence
"""

# 5. Disease -> PREVENTED_BY -> Prevention
Q_DISEASE_PREVENTION = """
MATCH (d:Disease)-[r:PREVENTED_BY]->(pr:Prevention)
WHERE toLower(d.name) CONTAINS toLower($disease) OR toLower($disease) CONTAINS toLower(d.name)
RETURN
    d.name AS disease,
    pr.description AS prevention,
    type(r) AS rel_type,
    r.document_id AS document_id,
    r.source AS source,
    r.page AS page,
    r.organization AS organization,
    r.evidence AS raw_evidence
"""

# 6. Crop -> GROWS_IN -> Soil
Q_CROP_SOIL = """
MATCH (c:Crop)-[r:GROWS_IN]->(s:Soil)
WHERE toLower(c.name) = toLower($crop)
RETURN
    c.name AS crop,
    s.name AS soil,
    s.description AS soil_desc,
    type(r) AS rel_type,
    r.document_id AS document_id,
    r.source AS source,
    r.page AS page,
    r.organization AS organization,
    r.evidence AS raw_evidence
"""

# 7. Crop -> SUITABLE_FOR -> Climate
Q_CROP_CLIMATE = """
MATCH (c:Crop)-[r:SUITABLE_FOR]->(cl:Climate)
WHERE toLower(c.name) = toLower($crop)
RETURN
    c.name AS crop,
    cl.name AS climate,
    cl.description AS climate_desc,
    type(r) AS rel_type,
    r.document_id AS document_id,
    r.source AS source,
    r.page AS page,
    r.organization AS organization,
    r.evidence AS raw_evidence
"""
